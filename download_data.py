"""Download datasets into ./data so all experiments share one copy.

Usage:
    python download_data.py            # MNIST only
    python download_data.py mnist fashion cifar10
"""
import sys
from pathlib import Path

from torchvision import datasets

ROOT = Path(__file__).parent / "data"

DATASETS = {
    "mnist": datasets.MNIST,
    "fashion": datasets.FashionMNIST,
    "kmnist": datasets.KMNIST,
    "cifar10": datasets.CIFAR10,
}


def fetch(name):
    cls = DATASETS[name]
    for train in (True, False):
        ds = cls(root=ROOT, train=train, download=True)
        split = "train" if train else "test"
        print(f"  {name} {split}: {len(ds)} samples")


if __name__ == "__main__":
    names = sys.argv[1:] or ["mnist"]
    for name in names:
        if name not in DATASETS:
            sys.exit(f"unknown dataset {name!r}; pick from {list(DATASETS)}")
        print(f"{name} -> {ROOT}")
        fetch(name)
