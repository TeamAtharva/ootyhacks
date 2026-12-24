"""M5 second attempt: SegFormer with a whole-picture fire check in front of the fire mask.

The first run (m5_train.py) failed because the camera stretches brightness per picture, so cold
ground looks bright. Changes here, all chosen on training and practice pictures only:
  1. every batch of 4 holds one no-fire picture;
  2. the loss also asks "is there any fire in this picture?";
  3. wider brightness changes, so overall brightness is a weaker clue;
  4. the epoch, the pixel cut and the picture check allow no false fire on practice pictures.
The picture check follows the idea in https://arxiv.org/abs/2111.03129 (simplified to one score).

  python app/vision/m5_gate.py            train; never predicts on the test pictures
  python app/vision/m5_gate.py --score    score the test pictures, once
  python app/vision/m5_gate.py --export   write the best checkpoint as m5.onnx for m5_read.py
  python app/vision/m5_gate.py --cv --epochs 15 --seeds 0 1   grouped time-block cross-validation
"""
import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from app.vision import m5_train as m

TOP = m.MIN_PIXELS  # the picture score is the 20th highest pixel, matching the false-fire rule
CUTS = np.arange(-4, 16, 0.5)


def make_batch(d, index, rng, device):
    images, masks = [], []
    for i in index:
        left = rng.integers(0, d["image"].shape[2] - 512 + 1)
        a, y = d["image"][i][:, left:left + 512], d["mask"][i][:, left:left + 512]
        if rng.random() < 0.5:
            a, y = a[:, ::-1], y[:, ::-1]
        if rng.random() < 0.5:
            a, y = a[::-1], y[::-1]
        gamma, gain = np.exp(rng.uniform(-0.7, 0.7)), rng.uniform(0.8, 1.2)
        images.append(np.clip(255 * gain * (a / 255.0) ** gamma, 0, 255).astype(np.float32))
        masks.append(y)
    y = torch.from_numpy(np.stack(masks)).to(device).float()[:, None]
    return m.to_input(np.stack(images), device), y


def picture_score(logit):
    return logit.flatten(1).topk(TOP, dim=1).values[:, -1]


def loss_of(logit, y):
    logit = logit.float()
    has_fire = (y.flatten(1).sum(1) >= TOP).float()
    return m.loss_of(logit, y) + 0.5 * F.binary_cross_entropy_with_logits(picture_score(logit), has_fire)


@torch.no_grad()
def logits(model, image, device):
    model.eval()
    out = []
    for i in range(0, len(image), 8):
        with torch.autocast("cuda", enabled=device == "cuda"):
            z = model(m.to_input(image[i:i + 8], device))
        out.append(z[:, 0].float())
    return torch.cat(out)


def gated(z, gate, cut):
    """Fire mask: a pixel counts only if its picture passes the fire check."""
    return (z >= cut) & (picture_score(z) >= gate)[:, None, None]


def choose(z, mask, fire):
    """Practice only: the gate halfway between the classes, then the pixel cut with the best F1."""
    top = picture_score(z).cpu().numpy()
    high = float(top[~fire].max())
    above = top[fire][top[fire] > high]
    if not len(above):
        return None
    gate = float((high + above.min()) / 2)
    truth, best = torch.from_numpy(mask).to(z.device), None
    for cut in CUTS:
        said = gated(z, gate, cut)
        tp = int((said & truth).sum())
        f1 = 2 * tp / max(int(said.sum()) + int(truth.sum()), 1)
        if best is None or f1 > best["f1"]:
            best = {"f1": f1, "cut": float(cut), "gate": gate}
    best["highest_no_fire_score"], best["lowest_fire_score"] = high, float(top[fire].min())
    return best


def score(z, pick, mask, fire):
    said = gated(z, pick["gate"], pick["cut"]).cpu().numpy().astype(np.uint8)
    r = m.measure(said, 1, mask, fire)
    r["cut"] = pick["cut"]
    seen = said[fire].any((1, 2))
    return {**r, "gate": pick["gate"], "fire_pictures": int(fire.sum()), "fire_pictures_missed": int((~seen).sum())}


class Export(nn.Module):
    """SegFormer-B0 with its 1/4-size logits raised to the picture size, as m5_read.py expects."""

    def __init__(self, model: m.SegFormer):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.model.net(x).logits
        return F.interpolate(logits, size=(512, 640), mode="bilinear", align_corners=False)


def grouped_folds(when, group, fire, k=4, seed=m.SEED):
    """Split capture-time blocks into k disjoint groups, balancing fire and no-fire counts."""
    ids = np.unique(group)
    times = np.array([when[group == g].min() for g in ids])
    ids = ids[np.argsort(times)]
    count = np.array([[(fire[group == g]).sum(), (~fire[group == g]).sum()] for g in ids], float)
    want = count.sum(0) / k
    rng, best = np.random.default_rng([seed, 4444]), (np.inf, None)
    for _ in range(30000):
        pick = rng.integers(0, k, len(ids))
        got = np.stack([count[pick == f].sum(0) for f in range(k)])
        cost = np.abs(got - want).sum() + 1000 * (got == 0).sum()
        if cost < best[0]:
            best = (cost, pick)
    if best[1] is None:
        raise SystemExit("could not build cross-validation folds")
    return [set(ids[best[1] == f].tolist()) for f in range(k)]


def practice_blocks(remaining, group, fire):
    """Pick whole remaining blocks for practice, near 18% fire / 20% no-fire, with both classes."""
    rem = sorted(int(g) for g in remaining)
    rem_at = np.isin(group, rem)
    rem_f, rem_n = int((rem_at & fire).sum()), int((rem_at & ~fire).sum())
    best = None
    for r in range(1, len(rem)):
        for sub in itertools.combinations(rem, r):
            at = np.isin(group, sub)
            pf, pn = int((at & fire).sum()), int((at & ~fire).sum())
            if pf == 0 or pn == 0:
                continue
            cost = abs(pf / rem_f - 0.18) + abs(pn / rem_n - 0.20)
            if best is None or cost < best[0]:
                best = (cost, set(sub), pf, pn)
    if best is None:
        raise SystemExit("could not build practice blocks")
    return best[1], best[2], best[3]


def cross_validate(d, data: Path, out: Path, epochs: int, seeds: list[int], device: str, folds: int = 4):
    """Grouped capture-time-block CV: every block is whole, and evaluation blocks are score-only."""
    group = m.blocks(d["when"], d["fire"])
    fold_sets = grouped_folds(d["when"], group, d["fire"], k=folds, seed=m.SEED)
    cv_dir, result_path = out / "cv_runs", out / "cv_results.json"
    cv_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for fi, eval_groups in enumerate(fold_sets, 1):
        rem = [int(g) for g in np.unique(group) if int(g) not in eval_groups]
        practice_groups, _, _ = practice_blocks(rem, group, d["fire"])
        train_groups = set(rem) - practice_groups
        assert not (eval_groups & practice_groups) and not (eval_groups & train_groups) and not (practice_groups & train_groups)
        part_raw = np.full(len(d["fire"]), -1, int)
        part_raw[np.isin(group, list(eval_groups))] = 2
        part_raw[np.isin(group, list(practice_groups))] = 1
        part_raw[np.isin(group, list(train_groups))] = 0
        part = m.guard(d["when"], part_raw)
        for k in (0, 1, 2):
            at = part == k
            if k != 2 and (not (at & d["fire"]).any() or not (at & ~d["fire"]).any()):
                raise SystemExit(f"fold {fi} part {k} lost a class after guard")
        train, practice, evaluation = part == 0, part == 1, part == 2
        if not (evaluation & d["fire"]).any() or not (evaluation & ~d["fire"]).any():
            raise SystemExit(f"fold {fi} evaluation lost a class after guard")
        # Brightness baseline uses a cut selected on this fold's practice pictures only.
        bright_cut = m.best_cut(d["image"][practice], d["mask"][practice])
        bright = m.measure(d["image"][evaluation], bright_cut, d["mask"][evaluation], d["fire"][evaluation])
        fold = {
            "fold": fi,
            "eval_groups": sorted(int(g) for g in eval_groups),
            "train_groups": sorted(int(g) for g in train_groups),
            "practice_groups": sorted(int(g) for g in practice_groups),
            "pictures_before_guard": {n: int((part_raw == k).sum()) for k, n in enumerate(("train", "practice", "evaluation"))},
            "pictures": {n: int((part == k).sum()) for k, n in enumerate(("train", "practice", "evaluation"))},
            "guard_left_out": int((part < 0).sum()),
            "brightness_rule": bright,
            "seeds": {},
        }
        print(f"fold {fi}/{folds} eval_groups={fold['eval_groups']} pictures={fold['pictures']} "
              f"brightness F1 {bright['f1']:.3f} false {bright['false_fire_pictures']}/{bright['no_fire_pictures']} "
              f"guard_left_out={fold['guard_left_out']}", flush=True)
        fires, colds = np.flatnonzero(train & d["fire"]), np.flatnonzero(train & ~d["fire"])
        for seed in seeds:
            run_file = cv_dir / f"fold{fi}_seed{seed}.json"
            cached = None
            if run_file.exists():
                try:
                    cached = json.loads(run_file.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    cached = None
            if cached and cached.get("epochs") == epochs and cached.get("seed") == seed and cached.get("eval_groups") == fold["eval_groups"]:
                r = cached["result"]
                print(f"  seed {seed}: loaded {run_file}", flush=True)
            else:
                torch.manual_seed(seed)
                if device == "cuda":
                    torch.cuda.manual_seed_all(seed)
                model = m.SegFormer(data / "mit-b0").to(device)
                optimizer = torch.optim.AdamW(model.parameters(), 1e-4, weight_decay=0.01)
                scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
                plan = torch.optim.lr_scheduler.PolynomialLR(optimizer, epochs, 0.9)
                best_f1, best_state, best_pick, best_epoch = -1.0, None, None, 0
                for epoch in range(epochs):
                    start, rng, total = time.time(), np.random.default_rng([seed, epoch]), 0.0
                    model.train()
                    order = rng.permutation(fires)
                    order = order[:len(order) // 3 * 3].reshape(-1, 3)
                    cold = np.concatenate([rng.permutation(colds) for _ in range(len(order) // len(colds) + 1)])
                    for index, c in zip(order, cold):
                        x, y = make_batch(d, [*index, c], rng, device)
                        with torch.autocast("cuda", enabled=device == "cuda"):
                            z = model(x)
                        loss = loss_of(z, y)
                        if not torch.isfinite(loss):
                            raise SystemExit(f"fold {fi} seed {seed}: non-finite loss at epoch {epoch + 1}")
                        optimizer.zero_grad()
                        scaler.scale(loss).backward()
                        scaler.unscale_(optimizer)
                        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(optimizer)
                        scaler.update()
                        total += loss.item()
                    plan.step()
                    pick = choose(logits(model, d["image"][practice], device), d["mask"][practice], d["fire"][practice])
                    note = ""
                    if pick and pick["f1"] > best_f1:
                        best_f1, best_pick, best_epoch = pick["f1"], pick, epoch + 1
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                        note = "  <- best"
                    shown = "no usable gate" if not pick else f"F1 {pick['f1']:.3f} cut {pick['cut']:.1f} gate {pick['gate']:.1f}"
                    print(f"  fold {fi} seed {seed} epoch {epoch + 1}/{epochs} loss {total / max(len(order), 1):.3f} "
                          f"practice {shown} {time.time() - start:.0f}s{note}", flush=True)
                if best_state is None:
                    r = {"error": "no usable gate on practice", "passes": False}
                else:
                    model.load_state_dict(best_state)
                    z_eval = logits(model, d["image"][evaluation], device)
                    r = score(z_eval, best_pick, d["mask"][evaluation], d["fire"][evaluation])
                    r["epoch"] = best_epoch
                    r["epochs"] = epochs
                    r["seed"] = seed
                    r["chosen_on_practice"] = best_pick
                    r["gain_over_brightness_f1"] = r["f1"] - bright["f1"]
                    r["passes"] = bool(r["f1"] >= m.LIMITS["f1"]
                                       and r["false_fire_share"] <= m.LIMITS["false_fire_share"]
                                       and r["gain_over_brightness_f1"] >= m.LIMITS["gain_over_brightness_f1"])
                payload = {"fold": fi, "seed": seed, "epochs": epochs, "eval_groups": fold["eval_groups"], "result": r}
                run_file.write_text(json.dumps(payload, indent=1), encoding="utf-8")
                model.cpu()
                if device == "cuda":
                    torch.cuda.empty_cache()
            fold["seeds"][str(seed)] = r
            if "f1" in r:
                print(f"  fold {fi} seed {seed} EVAL F1 {r['f1']:.3f} IoU {r['iou']:.3f} precision {r['precision']:.3f} "
                      f"recall {r['recall']:.3f} false {r['false_fire_pictures']}/{r['no_fire_pictures']} "
                      f"missed {r['fire_pictures_missed']}/{r['fire_pictures']} gain {r['gain_over_brightness_f1']:+.3f} "
                      f"pass={r['passes']}", flush=True)
            else:
                print(f"  fold {fi} seed {seed} EVAL {r}", flush=True)
        rows.append(fold)

    def summarize(values):
        arr = np.asarray(values, float)
        return {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
                "min": float(arr.min()), "max": float(arr.max()), "values": [float(v) for v in arr]}

    metrics = ("f1", "iou", "precision", "recall", "false_fire_pictures", "no_fire_pictures",
               "false_fire_share", "fire_pictures_missed", "fire_pictures", "gain_over_brightness_f1")
    summary = {"by_seed": {}}
    for seed in seeds:
        items = [f["seeds"][str(seed)] for f in rows if str(seed) in f["seeds"] and "f1" in f["seeds"][str(seed)]]
        summary["by_seed"][str(seed)] = {
            "folds": len(items),
            "folds_passed": sum(bool(r.get("passes")) for r in items),
            **{k: summarize([r[k] for r in items]) for k in metrics if items},
        }
    all_items = [r for f in rows for r in f["seeds"].values() if "f1" in r]
    summary["combined"] = {
        "runs": len(all_items),
        "runs_passed": sum(bool(r.get("passes")) for r in all_items),
        **{k: summarize([r[k] for r in all_items]) for k in metrics if all_items},
    }
    report = {
        "evidence": "FLAME 3 subset, one Oregon burn; not PS1 evidence",
        "evaluation": "grouped capture-time-block cross-validation; no capture block is shared between train, practice and evaluation",
        "warning": "Epoch, cut and gate are selected on each fold's practice pictures only; evaluation blocks are scored once after selection.",
        "rules": m.LIMITS,
        "grouping": {"session_gap_s": m.SESSION_GAP, "block_s": m.BLOCK, "guard_s": m.GUARD,
                     "folds": folds, "fold_seed": m.SEED, "seeds": list(seeds), "epochs": epochs,
                     "practice_targets": {"fire": 0.18, "no_fire": 0.20}},
        "command": "python app/vision/m5_gate.py --cv --epochs %d --seeds %s" % (epochs, " ".join(str(s) for s in seeds)),
        "versions": {"torch": torch.__version__, "numpy": np.__version__},
        "folds": rows,
        "summary": summary,
    }
    result_path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"wrote {result_path}", flush=True)
    for seed in seeds:
        s = summary["by_seed"][str(seed)]
        print(f"summary seed {seed}: F1 mean {s['f1']['mean']:.3f} +/- {s['f1']['std']:.3f}, "
              f"false fire {s['false_fire_pictures']['mean']:.1f} +/- {s['false_fire_pictures']['std']:.1f} "
              f"of {s['no_fire_pictures']['mean']:.1f}, passed {s['folds_passed']}/{s['folds']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=m.DATA)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--score", action="store_true", help="score the test pictures, once")
    ap.add_argument("--export", action="store_true", help="write the best checkpoint as m5.onnx")
    ap.add_argument("--cv", action="store_true", help="run grouped capture-time-block cross-validation")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="model seeds for --cv (default: 0)")
    ap.add_argument("--folds", type=int, default=4, help="number of grouped folds for --cv")
    a = ap.parse_args()
    out = a.out or a.data / "runs_gate"
    out.mkdir(parents=True, exist_ok=True)
    best_path, result_path = out / "segformer_gate_best.pt", out / "results.json"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(m.SEED)

    if a.export:
        s = torch.load(best_path, map_location="cpu", weights_only=True)
        model = m.SegFormer(a.data / "mit-b0")
        model.load_state_dict(s["model"])
        wrapper = Export(model).eval()
        dummy = torch.zeros(1, 3, 512, 640, dtype=torch.float32)
        target, temp = out / "m5.onnx", out / "m5.exporting.onnx"
        with torch.no_grad():
            torch.onnx.export(wrapper, (dummy,), str(temp), input_names=["x"], output_names=["logits"],
                              opset_version=17, dynamo=False)
        os.replace(temp, target)
        print(f"wrote {target} (epoch {s['epoch']}, pick {s['pick']})")
        return

    d = m.prepare(a.data)
    if a.cv:
        cross_validate(d, a.data, out, a.epochs, a.seeds or [m.SEED], device, folds=a.folds)
        return
    part = m.guard(d["when"], m.split(m.blocks(d["when"], d["fire"]), d["fire"]))
    model = m.SegFormer(a.data / "mit-b0").to(device)

    if a.score:
        if result_path.exists():
            raise SystemExit(f"{result_path} exists: the test pictures were already scored.")
        s = torch.load(best_path, map_location=device, weights_only=True)
        model.load_state_dict(s["model"])
        rows = {}
        for name, k in (("practice", 1), ("test", 2)):
            at = part == k
            rows[name] = score(logits(model, d["image"][at], device), s["pick"], d["mask"][at], d["fire"][at])
        base = json.loads((m.ROOT / "docs/vision/m5_eval.json").read_text(encoding="utf-8"))["results"]["brightness_rule"]["f1"]
        t = rows["test"]
        passes = bool(t["f1"] >= m.LIMITS["f1"] and t["false_fire_share"] <= m.LIMITS["false_fire_share"]
                      and t["f1"] - base >= m.LIMITS["gain_over_brightness_f1"])
        report = {"evidence": "FLAME 3 subset, one Oregon burn; not PS1 evidence",
                  "warning": "Second attempt. The same test pictures were scored once before, for the first M5 run.",
                  "rules": m.LIMITS, "command": "python app/vision/m5_gate.py --score", "seed": m.SEED,
                  "epoch": s["epoch"], "epochs": s["epochs"], "chosen_on_practice": s["pick"],
                  "versions": {"torch": torch.__version__, "numpy": np.__version__}, "results": rows, "passes": passes}
        result_path.write_text(json.dumps(report, indent=1), encoding="utf-8")
        print(json.dumps(report, indent=1))
        return

    fires, colds = np.flatnonzero((part == 0) & d["fire"]), np.flatnonzero((part == 0) & ~d["fire"])
    val = part == 1
    optimizer = torch.optim.AdamW(model.parameters(), 1e-4, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    plan = torch.optim.lr_scheduler.PolynomialLR(optimizer, a.epochs, 0.9)
    best = -1.0
    for epoch in range(a.epochs):
        start, rng, total = time.time(), np.random.default_rng([m.SEED, epoch]), 0.0
        model.train()
        order = rng.permutation(fires)
        order = order[:len(order) // 3 * 3].reshape(-1, 3)
        cold = np.concatenate([rng.permutation(colds) for _ in range(len(order) // len(colds) + 1)])
        for index, c in zip(order, cold):
            x, y = make_batch(d, [*index, c], rng, device)
            with torch.autocast("cuda", enabled=device == "cuda"):
                z = model(x)
            loss = loss_of(z, y)
            if not torch.isfinite(loss):
                raise SystemExit(f"training broke down at epoch {epoch + 1}")
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total += loss.item()
        plan.step()
        pick = choose(logits(model, d["image"][val], device), d["mask"][val], d["fire"][val])
        note = ""
        if pick and pick["f1"] > best:
            best, note = pick["f1"], "  <- best"
            torch.save({"model": model.state_dict(), "pick": pick, "epoch": epoch + 1, "epochs": a.epochs}, best_path)
        shown = "no usable gate" if not pick else (
            f"F1 {pick['f1']:.3f} cut {pick['cut']:.1f} gate {pick['gate']:.1f} "
            f"no-fire max {pick['highest_no_fire_score']:.1f} fire min {pick['lowest_fire_score']:.1f}")
        print(f"epoch {epoch + 1}/{a.epochs} loss {total / len(order):.3f} practice {shown} {time.time() - start:.0f}s{note}", flush=True)


if __name__ == "__main__":
    main()
