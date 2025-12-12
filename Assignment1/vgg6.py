
import torch
import torch.nn as nn

_ACTS = {
    # store factories that return a new nn.Module instance each call
    "relu": lambda: nn.ReLU(inplace=True),
    "sigmoid": lambda: nn.Sigmoid(),
    "tanh": lambda: nn.Tanh(),
    "silu": lambda: nn.SiLU(inplace=True),
    "gelu": lambda: nn.GELU()
}

def get_activation(name: str) -> nn.Module:
    """Return a fresh activation module for the given name.

    The previous implementation attempted to re-create an activation by
    calling the instance's class with the instance __dict__ as kwargs,
    which passed internal attributes such as 'training' to the ctor and
    caused TypeError for modules whose __init__ doesn't accept those
    kwargs (e.g. ReLU).
    """
    name = (name or "relu").lower()
    if name not in _ACTS:
        raise ValueError(f"Unsupported activation: {name}. Choose from {list(_ACTS.keys())}")
    # call the factory to get a new module instance
    return _ACTS[name]()

class VGG6(nn.Module):
    """A compact VGG-like CNN with 6 conv layers for CIFAR-10 (3x32x32)."""
    def __init__(self, num_classes: int = 10, activation: str = "relu", dropout: float = 0.3):
        super().__init__()
        act = lambda: get_activation(activation)

        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1), act(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1), act(),
            nn.MaxPool2d(2, 2),  # 16x16

            nn.Conv2d(64, 128, kernel_size=3, padding=1), act(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1), act(),
            nn.MaxPool2d(2, 2),  # 8x8

            nn.Conv2d(128, 256, kernel_size=3, padding=1), act(),
            nn.Conv2d(256, 256, kernel_size=3, padding=1), act(),
            nn.MaxPool2d(2, 2)   # 4x4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256*4*4, 512), act(), nn.Dropout(p=dropout),
            nn.Linear(512, 256), act(), nn.Dropout(p=dropout),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
