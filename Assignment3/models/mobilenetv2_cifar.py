import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

class MobileNetV2CIFAR(nn.Module):
    def __init__(self, num_classes=10, width_mult=1.0, pretrained=False):
        super().__init__()
        if pretrained:
            base = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
        else:
            base = mobilenet_v2(weights=None)

        # Modify first conv: stride 1 for CIFAR-10
        first_conv = base.features[0][0]
        if first_conv.kernel_size == (3, 3):
            base.features[0][0] = nn.Conv2d(
                3,
                first_conv.out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            )

        # Replace classifier
        in_features = base.classifier[1].in_features
        base.classifier[1] = nn.Linear(in_features, num_classes)

        self.model = base

    def forward(self, x):
        return self.model(x)

def mobilenetv2_cifar10(width_mult=1.0, pretrained=False, num_classes=10):
    return MobileNetV2CIFAR(
        num_classes=num_classes,
        width_mult=width_mult,
        pretrained=pretrained,
    )
