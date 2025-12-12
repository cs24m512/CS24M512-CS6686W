
from typing import Tuple
import torch
from torch.utils.data import DataLoader, random_split
import torchvision
import torchvision.transforms as T

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)

def get_transforms(use_augment: bool = True):
    if use_augment:
        train_tf = T.Compose([
            T.RandomHorizontalFlip(),
            T.RandomCrop(32, padding=4),
            T.ToTensor(),
            T.Normalize(CIFAR10_MEAN, CIFAR10_STD)
        ])
    else:
        train_tf = T.Compose([
            T.ToTensor(),
            T.Normalize(CIFAR10_MEAN, CIFAR10_STD)
        ])
    test_tf = T.Compose([
        T.ToTensor(),
        T.Normalize(CIFAR10_MEAN, CIFAR10_STD)
    ])
    return train_tf, test_tf

def get_cifar10(data_dir: str, batch_size: int = 128, num_workers: int = 2, val_split: int = 5000, use_augment: bool=True):
    train_tf, test_tf = get_transforms(use_augment)
    train_ds_full = torchvision.datasets.CIFAR10(root=data_dir, train=True, download=True, transform=train_tf)
    test_ds = torchvision.datasets.CIFAR10(root=data_dir, train=False, download=True, transform=test_tf)

    if val_split > 0:
        val_len = val_split
        train_len = len(train_ds_full) - val_len
        train_ds, val_ds = random_split(train_ds_full, [train_len, val_len], generator=torch.Generator().manual_seed(123))
    else:
        train_ds, val_ds = train_ds_full, None

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True) if val_ds is not None else None
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return train_loader, val_loader, test_loader
