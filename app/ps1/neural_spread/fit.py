"""Paired neural training. Both architectures see identical windows and labels."""
import numpy as np
import torch
import torch.nn.functional as F

from .model import constrain

BATCH = 16
CROP = 40
LR = 0.002


def train_member(factory, x, y, burnable, seed, steps):
    # Independent crop RNG so architecture-specific initialization cannot change sampling.
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = factory(x.shape[1]).to(x.device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=LR)
    tiles = torch.cat((x, y, burnable[:, None]), dim=1)
    offsets = torch.arange(CROP, device=x.device)
    for _ in range(steps):
        ids, rows, cols = torch.as_tensor(
            rng.integers([len(x), 65 - CROP, 65 - CROP], size=(BATCH, 3)),
            device=x.device).T
        batch = tiles[ids[:, None, None], :, rows[:, None, None] + offsets[:, None],
                      cols[:, None, None] + offsets].permute(0, 3, 1, 2)
        if rng.random() < .5:
            batch = batch.flip(3)
        batch = torch.rot90(batch, int(rng.integers(4)), (2, 3))
        image, label, mask = batch.split((x.shape[1], y.shape[1], 1), dim=1)
        logits = net(image.contiguous(memory_format=torch.channels_last))
        loss = F.binary_cross_entropy_with_logits(logits, label, reduction="none")
        loss = (loss * mask).sum() / (mask.sum().clamp_min(1) * y.shape[1])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return net.eval()


def ensemble(factory, x, y, mask, test_x, test_mask, seeds, steps):
    outputs = []
    for seed in seeds:
        net = train_member(factory, x, y, mask, seed, steps)
        with torch.no_grad():
            outputs.append(net(test_x).sigmoid())
        print(f"{factory.__name__} seed {seed} complete", flush=True)
    # Project once after averaging, in the same order as forecast.apply_constraints.
    mean = torch.stack(outputs).mean(0)
    return constrain(mean, test_mask).cpu().numpy()
