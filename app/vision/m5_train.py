"""Train the M5 thermal-picture fire reader on the FLAME 3 subset. Offline, resumable, one window of progress.

Input is the ordinary thermal picture (brightness only). The answer mask is "80 C or hotter" from the matching
temperature file, as in arXiv 2609.01390. Models: SegFormer-B0 (NeurIPS 2021) and a plain U-Net.
Frames are grouped by capture time, so neighbouring frames never sit in both training and test. Most no-fire
pictures come from one flight, so the false-fire check uses other minutes of a flight seen in training.
FLAME 3 is one Oregon burn and separate evidence: nothing here is a PS1 result.

    python app/vision/m5_train.py            train both models, then score once on the test groups
    python app/vision/m5_train.py --check    show the split and stop
"""
import argparse
import json
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("USE_HUB_KERNELS", "NO")  # keep the local backbone offline on recent transformers
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "vision" / "flame3"
HOT = 80.0             # degrees C, the paper's fire rule
SESSION_GAP = 600      # seconds without a picture that starts a new group
BLOCK, GUARD = 90, 15  # seconds: see blocks() and guard()
MIN_PIXELS = 20        # a no-fire picture with this many wrong pixels counts as a false fire
SEED = 0
LIMITS = {"gain_over_brightness_f1": 0.05, "false_fire_share": 0.05, "f1": 0.70}


def prepare(data: Path) -> dict:
    """Read every picture and temperature file once and keep them in one cache file."""
    cache = data / "cache.npz"
    if cache.exists():
        with np.load(cache) as z:
            return {k: z[k] for k in z.files}
    import warnings
    import rasterio
    warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning)
    from PIL import Image
    out = {"image": [], "mask": [], "fire": [], "when": [], "name": []}
    for kind in ("fire", "nofire"):
        for jpg in sorted((data / kind / "jpg").glob("*.JPG")):
            with Image.open(jpg) as im:
                when = datetime.strptime(str(im.getexif()[306]), "%Y:%m:%d %H:%M:%S").timestamp()
                image = np.asarray(im.convert("L"))
            with rasterio.open(data / kind / "tiff" / f"{jpg.stem}.TIFF") as src:
                heat = src.read(1)
            if image.shape != heat.shape:
                raise ValueError(f"{kind}/{jpg.name}: picture and temperature sizes differ")
            for key, value in zip(out, (image, heat >= HOT, kind == "fire", when, f"{kind}/{jpg.stem}")):
                out[key].append(value)
    if not out["name"]:
        raise SystemExit(f"No pictures found under {data}")
    out = {k: np.array(v) for k, v in out.items()}
    np.savez_compressed(cache, **out)
    return out


def groups(when: np.ndarray, gap: float = SESSION_GAP) -> np.ndarray:
    """Number the capture sessions: a pause longer than `gap` seconds starts a new one."""
    order = np.argsort(when, kind="stable")
    number = np.empty(len(when), int)
    number[order] = np.concatenate([[0], np.cumsum(np.diff(when[order]) > gap)])
    return number


def blocks(when: np.ndarray, fire: np.ndarray) -> np.ndarray:
    """Capture sessions, but the session holding most no-fire pictures is cut into 90-second blocks.

    108 of the 116 no-fire pictures come from one flight, so whole sessions cannot give every part some."""
    number = groups(when)
    main = np.bincount(number[~fire]).argmax()
    at = number == main
    number[at] = number.max() + 1 + ((when[at] - when[at].min()) // BLOCK).astype(int)
    return np.unique(number, return_inverse=True)[1]


def guard(when: np.ndarray, part: np.ndarray) -> np.ndarray:
    """Drop (-1) pictures taken within GUARD seconds of a picture in another part."""
    near = np.abs(when[:, None] - when[None]) <= GUARD
    return np.where((near & (part[:, None] != part[None])).any(1), -1, part)


def split(group: np.ndarray, fire: np.ndarray, seed: int = SEED) -> np.ndarray:
    """Whole groups go to train (0), practice (1) or test (2), near 70/15/15 for fire and 50/20/30 for no-fire pictures.

    Chosen by picture counts only, before any training, from 20,000 random assignments."""
    ids, rng = np.unique(group), np.random.default_rng(seed)
    count = np.array([[(fire[group == g]).sum(), (~fire[group == g]).sum()] for g in ids], float)
    share = count / count.sum(0)
    want, best = np.array([[0.70, 0.50], [0.15, 0.20], [0.15, 0.30]]), (np.inf, None)
    for _ in range(20000):
        pick = rng.choice(3, len(ids), p=want[:, 0])
        got = np.stack([share[pick == k].sum(0) for k in range(3)])
        cost = np.abs(got - want).sum() + 10 * (got == 0).sum()
        if cost < best[0]:
            best = (cost, pick)
    return best[1][np.searchsorted(ids, group)]


class UNet(nn.Module):
    def __init__(self, c=(32, 64, 128, 256, 512)):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())
        self.down = nn.ModuleList([block(i, o) for i, o in zip((3,) + c[:-1], c)])
        self.up = nn.ModuleList([block(c[i] + c[i - 1], c[i - 1]) for i in range(len(c) - 1, 0, -1)])
        self.head = nn.Conv2d(c[0], 1, 1)

    def forward(self, x):
        keep = []
        for i, layer in enumerate(self.down):
            x = layer(x if i == 0 else F.max_pool2d(x, 2))
            keep.append(x)
        for layer, skip in zip(self.up, keep[-2::-1]):
            x = layer(torch.cat([F.interpolate(x, scale_factor=2), skip], 1))
        return self.head(x)


class SegFormer(nn.Module):
    def __init__(self, start: Path):
        super().__init__()
        from transformers import SegformerForSemanticSegmentation
        from transformers.utils import logging
        logging.set_verbosity_error()
        logging.disable_progress_bar()
        self.net = SegformerForSemanticSegmentation.from_pretrained(start, num_labels=1, local_files_only=True)

    def forward(self, x):
        return F.interpolate(self.net(x).logits, x.shape[-2:], mode="bilinear", align_corners=False)


def to_input(image: np.ndarray, device: str) -> torch.Tensor:
    x = torch.from_numpy(np.ascontiguousarray(image)).to(device).float()[:, None] / 255
    return ((x - 0.449) / 0.226).expand(-1, 3, -1, -1)


def batch(d: dict, index: np.ndarray, rng: np.random.Generator, device: str):
    images, masks = [], []
    for i in index:
        left = rng.integers(0, d["image"].shape[2] - 512 + 1)
        a, m = d["image"][i][:, left:left + 512], d["mask"][i][:, left:left + 512]
        if rng.random() < 0.5:
            a, m = a[:, ::-1], m[:, ::-1]
        if rng.random() < 0.5:
            a, m = a[::-1], m[::-1]
        gamma, gain = rng.uniform(0.8, 1.25), rng.uniform(0.85, 1.15)
        images.append(np.clip(255 * gain * (a / 255.0) ** gamma, 0, 255).astype(np.float32))
        masks.append(m)
    y = torch.from_numpy(np.stack(masks)).to(device).float()[:, None]
    return to_input(np.stack(images), device), y


def loss_of(logit, y):
    logit = logit.float()
    p = torch.sigmoid(logit)
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
    return F.binary_cross_entropy_with_logits(logit, y) + dice


@torch.no_grad()
def predict(model, image: np.ndarray, device: str) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(image), 8):
        with torch.autocast("cuda", enabled=device == "cuda"):
            p = torch.sigmoid(model(to_input(image[i:i + 8], device)).float())
        out.append((p[:, 0] * 255).round().byte().cpu().numpy())
    return np.concatenate(out)


def measure(value: np.ndarray, cut: float, mask: np.ndarray, fire: np.ndarray) -> dict:
    """Pixels pooled over all pictures, plus the share of no-fire pictures with a false fire."""
    said = value >= cut
    tp, fp, fn = int((said & mask).sum()), int((said & ~mask).sum()), int((~said & mask).sum())
    false = (said[~fire] & ~mask[~fire]).sum((1, 2)) >= MIN_PIXELS
    return {"cut": float(cut), "f1": 2 * tp / max(2 * tp + fp + fn, 1), "iou": tp / max(tp + fp + fn, 1),
            "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
            "false_fire_pictures": int(false.sum()), "no_fire_pictures": int((~fire).sum()),
            "false_fire_share": float(false.mean()) if len(false) else 1.0}


def best_cut(value: np.ndarray, mask: np.ndarray) -> float:
    """The cut from 1 to 255 with the best F1, from two histograms."""
    hit = np.bincount(value[mask], minlength=256)[::-1].cumsum()[::-1]
    miss = np.bincount(value[~mask], minlength=256)[::-1].cumsum()[::-1]
    f1 = 2 * hit / np.maximum(hit + miss + mask.sum(), 1)
    return float(np.argmax(f1[1:]) + 1)


def stretch(image: np.ndarray) -> np.ndarray:
    """The brightness stretch in the current M5 code: darkest pixel to 0, brightest to 255."""
    a = image.astype(np.float32)
    lo, hi = a.min((1, 2), keepdims=True), a.max((1, 2), keepdims=True)
    return (255 * (a - lo) / np.maximum(hi - lo, 1e-6)).round().astype(np.uint8)


def clock(seconds: float) -> str:
    return f"{int(seconds // 60)} min {int(seconds % 60):02d} s"


def save(obj, path: Path):
    """Write to a side file first, so a power cut cannot leave half a checkpoint."""
    temp = path.with_suffix(".tmp")
    torch.save(obj, temp)
    os.replace(temp, path)


def train(name: str, model, d: dict, part: np.ndarray, epochs: int, out: Path, device: str, say, later: int):
    """Train one model. Practice pictures pick the epoch; the test groups are never read here."""
    path, best_path = out / f"{name}_last.pt", out / f"{name}_best.pt"
    optimizer = torch.optim.AdamW(model.parameters(), 1e-4 if name == "segformer" else 1e-3, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    plan = torch.optim.lr_scheduler.PolynomialLR(optimizer, epochs, 0.9)
    first, best = 0, -1.0
    if path.exists():
        s = torch.load(path, map_location=device, weights_only=True)
        if s["epochs"] != epochs:
            raise SystemExit(f"{path} is from a {s['epochs']}-epoch run. Use another --out folder.")
        model.load_state_dict(s["model"])
        optimizer.load_state_dict(s["optimizer"])
        scaler.load_state_dict(s["scaler"])
        plan.load_state_dict(s["plan"])
        first, best = s["epoch"], s["best"]
        say(f"{name}: continuing after epoch {first} of {epochs}")
    where, val = np.flatnonzero(part == 0), part == 1
    times = []
    for epoch in range(first, epochs):
        rng, start, total = np.random.default_rng([SEED, epoch]), time.time(), 0.0
        model.train()
        order = rng.permutation(where)
        order = order[:len(order) // 4 * 4].reshape(-1, 4)
        for n, index in enumerate(order, 1):
            x, y = batch(d, index, rng, device)
            with torch.autocast("cuda", enabled=device == "cuda"):
                logit = model(x)
            loss = loss_of(logit, y)
            if not torch.isfinite(loss):
                raise SystemExit(f"{name}: training broke down at epoch {epoch + 1} (loss is not a number)")
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total += loss.item()
            bar = "#" * (20 * n // len(order))
            print(f"\r  {name} epoch {epoch + 1}/{epochs} [{bar:<20}] {n}/{len(order)}", end="", flush=True)
        plan.step()
        p = predict(model, d["image"][val], device)
        score = measure(p, best_cut(p, d["mask"][val]), d["mask"][val], d["fire"][val])
        note = ""
        if score["f1"] > best:
            best, note = score["f1"], "  <- best so far"
            save({"model": model.state_dict(), "cut": score["cut"], "epoch": epoch + 1}, best_path)
        save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
              "plan": plan.state_dict(), "epoch": epoch + 1, "best": best, "epochs": epochs}, path)
        times.append(time.time() - start)
        left = float(np.mean(times[-5:])) * (epochs - epoch - 1)
        print("\r" + " " * 78 + "\r", end="")
        say(f"{name} epoch {epoch + 1:>2}/{epochs}  loss {total / len(order):.3f}  practice F1 {score['f1']:.3f}  "
            f"IoU {score['iou']:.3f}  this model: {clock(left)} left"
            + (f" (+{later} more model)" if later else "") + note)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    out = a.out or a.data / "runs"
    out.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":  # keep the laptop awake while this window runs
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    log = open(out / "progress.log", "a", encoding="utf-8")

    def say(text):
        line = f"{datetime.now():%H:%M:%S}  {text}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    random.seed(SEED)
    np.random.seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    say("Running on " + (torch.cuda.get_device_name() if device == "cuda" else "the processor (slow: no graphics card found)"))
    say("Reading pictures (the first time takes a minute)")
    d = prepare(a.data)
    group = blocks(d["when"], d["fire"])
    part = guard(d["when"], split(group, d["fire"]))
    say(f"{(part < 0).sum()} pictures left out because they sit too close in time to another part")
    for k, label in enumerate(("train", "practice", "test")):
        at = part == k
        say(f"{label:<9}{at.sum():>4} pictures: {(at & d['fire']).sum()} fire, {(at & ~d['fire']).sum()} no fire, "
            f"{len(np.unique(group[at]))} time groups, {d['mask'][at].mean():.4f} of pixels are fire")
    if a.check:
        for g in np.unique(group):
            at = group == g
            t = d["when"][at]
            say(f"group {g}: {datetime.fromtimestamp(t.min())} to {datetime.fromtimestamp(t.max()):%H:%M:%S}, "
                f"{(at & d['fire']).sum()} fire, {(at & ~d['fire']).sum()} no fire, part {part[at].max()}, "
                f"hot share {d['mask'][at].mean():.4f}")
        return

    start = time.time()
    models = {"segformer": lambda: SegFormer(a.data / "mit-b0"), "unet": UNet}
    for i, (name, build) in enumerate(models.items()):
        torch.manual_seed(SEED)
        train(name, build().to(device), d, part, a.epochs, out, device, say, len(models) - i - 1)
        torch.cuda.empty_cache()

    say("Scoring once on the test pictures")
    val, test = part == 1, part == 2
    mask, fire = d["mask"][test], d["fire"][test]
    result = {"brightness_rule": measure(d["image"][test], best_cut(d["image"][val], d["mask"][val]), mask, fire),
              "current_m5_rule": measure(stretch(d["image"][test]), 153, mask, fire)}  # 153 is its 0.6 cut
    for name, build in models.items():
        model, s = build().to(device), torch.load(out / f"{name}_best.pt", map_location=device, weights_only=True)
        model.load_state_dict(s["model"])
        r = {**measure(predict(model, d["image"][test], device), s["cut"], mask, fire), "epoch": s["epoch"]}
        r["passes"] = bool(r["f1"] >= LIMITS["f1"] and r["false_fire_share"] <= LIMITS["false_fire_share"]
                           and r["f1"] - result["brightness_rule"]["f1"] >= LIMITS["gain_over_brightness_f1"])
        result[name] = r
    report = {"evidence": "FLAME 3 subset, one Oregon burn; not PS1 evidence", "rules_set_before_training": LIMITS,
              "answer": f"temperature file >= {HOT} C", "false_fire_means": f">= {MIN_PIXELS} wrong pixels in a no-fire picture",
              "command": " ".join(["python", *sys.argv]), "seed": SEED, "epochs": a.epochs,
              "versions": {"torch": torch.__version__, "numpy": np.__version__},
              "pictures": {n: int((part == k).sum()) for k, n in enumerate(("train", "practice", "test"))},
              "test_pictures": d["name"][test].tolist(), "results": result}
    (out / "results.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    say("")
    say(f"{'TEST RESULT':<18}{'F1':>6}{'IoU':>7}{'false-fire pictures':>22}   pass?")
    for name, r in result.items():
        say(f"{name:<18}{r['f1']:>6.3f}{r['iou']:>7.3f}{r['false_fire_pictures']:>14} of {r['no_fire_pictures']:<4}   "
            + ({True: "YES", False: "no"}[r["passes"]] if "passes" in r else "(comparison)"))
    say(f"FINISHED in {clock(time.time() - start)}. Results: {out / 'results.json'}")


if __name__ == "__main__":
    main()
