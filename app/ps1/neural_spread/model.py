"""Small ResNet18-style U-Net, trained from scratch without torchvision."""
import torch
from torch import nn
from torch.nn import functional as F

TARGETS = ("burning_now", "affected_now", "new_affected_3", "new_affected_6")


class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout))
        self.shortcut = nn.Identity() if stride == 1 and cin == cout else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        return F.relu(self.main(x) + self.shortcut(x))


class ResNet18UNet(nn.Module):
    """Four groups of two residual blocks. Keep the first skip at full resolution."""
    def __init__(self, cin, width=16):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(cin, width, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(width), nn.ReLU())
        self.encoder = nn.ModuleList()
        self.decoder = nn.ModuleList()
        prev = width
        for i in range(4):
            channels = width * 2**i
            self.encoder.append(nn.Sequential(BasicBlock(prev, channels, 2 if i else 1),
                                              BasicBlock(channels, channels)))
            prev = channels
        for i in (2, 1, 0):
            channels = width * 2**i
            self.decoder.append(BasicBlock(prev + channels, channels))
            prev = channels
        self.out = nn.Conv2d(width, len(TARGETS), 1)

    def forward(self, x):
        x = self.stem(x)
        skips = []
        for block in self.encoder:
            x = block(x)
            skips.append(x)
        for block, skip in zip(self.decoder, reversed(skips[:-1])):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = block(torch.cat((x, skip), dim=1))
        return self.out(x)  # logits for BCEWithLogits


def small_unet(cin):
    """Use the actual PS1 network, replacing only its three-channel output in memory."""
    from models import make_unet
    model = make_unet(cin)
    model.out = nn.Conv2d(model.out.in_channels, len(TARGETS), 1)
    return model


def constrain(probs, burnable):
    """Project BCHW probabilities onto PS1 ordering rules. Mask shape is BHW."""
    b, a, n3, n6 = probs.unbind(1)
    p = torch.stack((b, torch.maximum(b, a), n3, torch.maximum(n3, n6)), dim=1)
    return p.masked_fill(~burnable[:, None].bool(), 0)
