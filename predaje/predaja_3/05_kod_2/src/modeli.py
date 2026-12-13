"""Mali VGG-, ResNet- i DenseNet-klasifikatori za rendgenske snimke prsnog koša u sivim tonovima."""

import torch
from torch import nn


def vgg_block(in_channels, out_channels):
    layers = []
    for channels in (in_channels, out_channels):
        layers.extend([
            nn.Conv2d(channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(out_channels),
        ])
    return nn.Sequential(*layers, nn.MaxPool2d(2), nn.Dropout(0.25))


class VGG(nn.Module):
    def __init__(self, channels=(32, 64, 128, 256, 256)):
        super().__init__()
        self.features = nn.Sequential(*[
            vgg_block(before, after) for before, after in zip((1, *channels), channels)
        ])
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(7 * 7 * channels[-1], 256),
            nn.ReLU(inplace=True), nn.BatchNorm1d(256), nn.Dropout(0.5), nn.Linear(256, 3),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def stem(channels):
    return nn.Sequential(
        nn.Conv2d(1, channels, 7, stride=2, padding=3, bias=False),
        nn.BatchNorm2d(channels), nn.ReLU(inplace=True), nn.MaxPool2d(3, stride=2, padding=1),
    )


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        return torch.relu(self.main(x) + self.shortcut(x))


class ResNet(nn.Module):
    def __init__(self, channels=(32, 64, 128, 256)):
        super().__init__()
        previous = channels[0]
        layers = [stem(previous)]
        for stage, width in enumerate(channels):
            layers.append(ResidualBlock(previous, width, stride=1 if stage == 0 else 2))
            layers.append(ResidualBlock(width, width))
            previous = width
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(previous, 3),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class DenseLayer(nn.Module):
    def __init__(self, channels, growth):
        super().__init__()
        self.layers = nn.Sequential(
            nn.BatchNorm2d(channels), nn.ReLU(inplace=True), nn.Conv2d(channels, 64, 1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.Conv2d(64, growth, 3, padding=1, bias=False),
        )

    def forward(self, x):
        return torch.cat((x, self.layers(x)), dim=1)


class DenseNet(nn.Module):
    def __init__(self, blocks=(4, 8, 12, 8), growth=16, channels=32):
        super().__init__()
        layers = [stem(channels)]
        for stage, depth in enumerate(blocks):
            for _ in range(depth):
                layers.append(DenseLayer(channels, growth))
                channels += growth
            if stage < len(blocks) - 1:
                layers.extend([
                    nn.BatchNorm2d(channels), nn.ReLU(inplace=True),
                    nn.Conv2d(channels, channels // 2, 1, bias=False), nn.AvgPool2d(2),
                ])
                channels //= 2
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.BatchNorm2d(channels), nn.ReLU(inplace=True), nn.AdaptiveAvgPool2d(1),
            nn.Flatten(), nn.Dropout(0.3), nn.Linear(channels, 3),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


MODELS = {"VGG": VGG, "ResNet": ResNet, "DenseNet": DenseNet}


def build_model(name):
    return MODELS[name]()
