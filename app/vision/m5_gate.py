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
"""
import argparse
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=m.DATA)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--score", action="store_true", help="score the test pictures, once")
    ap.add_argument("--export", action="store_true", help="write the best checkpoint as m5.onnx")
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
