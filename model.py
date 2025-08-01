import torch
import torch.nn as nn
from torchvision.models import efficientnet_b3, EfficientNet_B3_Weights

class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1

        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        x_out = self.conv1(x_cat)
        return self.sigmoid(x_out)

class CBAM(nn.Module):
    def __init__(self, in_planes, ratio=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.ca = ChannelAttention(in_planes, ratio)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        x = self.ca(x) * x
        x = self.sa(x) * x
        return x

class EfficientNetCBAM(nn.Module):
    def __init__(self, num_classes=2, pretrained=True):
        super(EfficientNetCBAM, self).__init__()
        weights = EfficientNet_B3_Weights.IMAGENET1K_V1 if pretrained else None
        base_model = efficientnet_b3(weights=weights)
        self.features = base_model.features

        # Insert CBAM modules after each MBConv block (which are nn.Sequential modules)
        modified_features = []
        for name, module in self.features.named_children():
            modified_features.append(module)
            if isinstance(module, nn.Sequential):
                out_channels = None
                for sub_module in reversed(list(module.modules())):
                    if isinstance(sub_module, nn.Conv2d):
                        out_channels = sub_module.out_channels
                        break
                if out_channels is not None:
                    modified_features.append(CBAM(out_channels))

        self.features = nn.Sequential(*modified_features)
        self.avgpool = base_model.avgpool

        # Get in_features from the Linear layer inside classifier Sequential
        in_features = None
        for layer in base_model.classifier:
            if isinstance(layer, nn.Linear):
                in_features = layer.in_features
                break
        if in_features is None:
            raise RuntimeError("Could not find Linear layer in EfficientNet classifier")

        self.classifier = nn.Sequential(
            nn.Dropout(p=0.3, inplace=True),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

def get_model(num_classes=2):
    print("Creating EfficientNet-B3 with CBAM model...")
    return EfficientNetCBAM(num_classes=num_classes, pretrained=True)
