"""Section 1 · the pipeline you optimise.

This file trains ResNet-18 for one epoch on 10k parcel-sized images and then
serves batched predictions. It is correct, and it is slow ON PURPOSE in
several places. Do not guess which: profile first (`python run.py s1 profile`),
name the bottleneck, change ONE thing, re-measure (`python run.py s1 bench --tag ...`).

Contract with the frozen benchmark (lab/s1/bench.py) — keep these names:
    build_model() -> nn.Module
    make_optimizer(model) -> torch.optim.Optimizer
    train_loader() / infer_loader() -> iterable of (x, y)   x: uint8 or float, any layout
    train_one_epoch(model, opt, loader, device) -> list[float]  (per-step losses)
    prepare_for_inference(model, device) -> nn.Module
    infer_step(model, x_on_device) -> logits   (x already moved by the bench)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

from lab.common import DATA

IMAGE_SIZE = 64          # the camera crop size used at the sorting station
BATCH_SIZE = 128
INFER_BATCH = 256
NUM_WORKERS = 0
MEAN, STD = (0.491, 0.482, 0.447), (0.247, 0.243, 0.262)


class ParcelImages(torch.utils.data.Dataset):
    """Returns the raw 32x32 uint8 HWC image. Resize + normalise happen on the GPU
    (see gpu_preprocess), batched, instead of per image with PIL on the CPU."""
    def __init__(self, split: str):
        d = np.load(DATA / "cifar10k.npz")
        self.x = torch.from_numpy(d[f"x_{split}"])          # N,32,32,3 uint8
        self.y = torch.from_numpy(d[f"y_{split}"]).long()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


_MEAN_STD: dict = {}


def gpu_preprocess(x: torch.Tensor) -> torch.Tensor:
    """uint8 NHWC 32x32 on device -> float NCHW 64x64, normalised (same as ToTensor+Normalize)."""
    key = x.device
    if key not in _MEAN_STD:
        _MEAN_STD[key] = (torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1),
                          torch.tensor(STD, device=x.device).view(1, 3, 1, 1))
    mean, std = _MEAN_STD[key]
    x = x.permute(0, 3, 1, 2).float().div_(255)
    x = F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
    return ((x - mean) / std).contiguous(memory_format=torch.channels_last)


def build_model() -> torch.nn.Module:
    # NHWC layout: what fp16 tensor-core conv kernels in cuDNN want
    return torchvision.models.resnet18(num_classes=10).to(memory_format=torch.channels_last)


def make_optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)


def train_loader():
    return torch.utils.data.DataLoader(ParcelImages("train"), batch_size=BATCH_SIZE,
                                       shuffle=True, num_workers=NUM_WORKERS)


def infer_loader():
    return torch.utils.data.DataLoader(ParcelImages("test"), batch_size=INFER_BATCH,
                                       shuffle=False, num_workers=NUM_WORKERS)


def train_one_epoch(model, opt, loader, device) -> list[float]:
    model.train()
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)   # fp16 needs loss scaling
    losses = []                       # stays on the GPU: no CPU<->GPU sync per step
    for step, (x, y) in enumerate(loader):
        x, y = x.to(device), y.to(device)
        x = gpu_preprocess(x)
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            loss = F.cross_entropy(model(x), y)
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        losses.append(loss.detach())
        if step % 100 == 0:
            print(f"  step {step:4d}  loss {torch.stack(losses[-100:]).mean().item():.3f}")
    return torch.stack(losses).float().cpu().tolist()   # one sync at the end


def prepare_for_inference(model, device):
    return model.to(device, memory_format=torch.channels_last).eval()


@torch.no_grad()
def infer_step(model, x):
    with torch.autocast(x.device.type, dtype=torch.float16, enabled=x.device.type == "cuda"):
        return model(gpu_preprocess(x))
