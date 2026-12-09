"""Arhitekture za eksperimente E1–E3 (PyTorch).

Ulaz: tenzor (N, 1, 224, 224) s vrijednostima u [0, 1].
Izlaz: jedan logit po slici (sigmoid se primjenjuje u funkciji gubitka, BCEWithLogitsLoss).
"""
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# E1: VGG-stil
# ---------------------------------------------------------------------------
def _vgg_blok(c_ul, c_izl):
    """Dvije konvolucije 3x3 (ReLU pa BN), MaxPool 2x2, Dropout 0,25."""
    return nn.Sequential(
        nn.Conv2d(c_ul, c_izl, 3, padding=1), nn.ReLU(inplace=True), nn.BatchNorm2d(c_izl),
        nn.Conv2d(c_izl, c_izl, 3, padding=1), nn.ReLU(inplace=True), nn.BatchNorm2d(c_izl),
        nn.MaxPool2d(2), nn.Dropout(0.25),
    )


class VGG(nn.Module):
    def __init__(self, kanali=(32, 64, 128, 256, 256)):
        super().__init__()
        blokovi, c = [], 1
        for k in kanali:
            blokovi.append(_vgg_blok(c, k))
            c = k
        self.znacajke = nn.Sequential(*blokovi)                     # 224 -> 7
        self.glava = nn.Sequential(
            nn.Flatten(),
            nn.Linear(7 * 7 * c, 256), nn.ReLU(inplace=True), nn.BatchNorm1d(256), nn.Dropout(0.5),
            nn.Linear(256, 1),
        )

    def forward(self, x):
        return self.glava(self.znacajke(x)).squeeze(1)


# ---------------------------------------------------------------------------
# E2: ResNet-stil
# ---------------------------------------------------------------------------
class ResBlok(nn.Module):
    """x -> Conv3x3 -> BN -> ReLU -> Conv3x3 -> BN -> (+ prečac) -> ReLU."""

    def __init__(self, c_ul, c_izl, korak=1):
        super().__init__()
        self.conv1 = nn.Conv2d(c_ul, c_izl, 3, stride=korak, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_izl)
        self.conv2 = nn.Conv2d(c_izl, c_izl, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_izl)
        self.relu = nn.ReLU(inplace=True)
        self.precac = nn.Identity()
        if korak != 1 or c_ul != c_izl:
            self.precac = nn.Sequential(nn.Conv2d(c_ul, c_izl, 1, stride=korak, bias=False),
                                        nn.BatchNorm2d(c_izl))

    def forward(self, x):
        y = self.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return self.relu(y + self.precac(x))


class ResNet(nn.Module):
    def __init__(self, kanali=(32, 64, 128, 256)):
        super().__init__()
        self.ulaz = nn.Sequential(
            nn.Conv2d(1, kanali[0], 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(kanali[0]), nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),                    # 224 -> 56
        )
        slojevi, c = [], kanali[0]
        for i, k in enumerate(kanali):
            korak = 1 if i == 0 else 2
            slojevi += [ResBlok(c, k, korak), ResBlok(k, k)]
            c = k
        self.znacajke = nn.Sequential(*slojevi)                     # 56 -> 7
        self.glava = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(c, 1))

    def forward(self, x):
        return self.glava(self.znacajke(self.ulaz(x))).squeeze(1)


# ---------------------------------------------------------------------------
# E3: DenseNet-stil
# ---------------------------------------------------------------------------
class GustiSloj(nn.Module):
    """BN -> ReLU -> Conv1x1 (64) -> BN -> ReLU -> Conv3x3 (rast) -> spajanje s ulazom."""

    def __init__(self, c_ul, rast=16, usko=64):
        super().__init__()
        self.sloj = nn.Sequential(
            nn.BatchNorm2d(c_ul), nn.ReLU(inplace=True), nn.Conv2d(c_ul, usko, 1, bias=False),
            nn.BatchNorm2d(usko), nn.ReLU(inplace=True), nn.Conv2d(usko, rast, 3, padding=1, bias=False),
        )

    def forward(self, x):
        return torch.cat([x, self.sloj(x)], dim=1)


def _prijelaz(c_ul, c_izl):
    """BN -> ReLU -> Conv1x1 (pola kanala) -> AvgPool 2x2."""
    return nn.Sequential(nn.BatchNorm2d(c_ul), nn.ReLU(inplace=True),
                         nn.Conv2d(c_ul, c_izl, 1, bias=False), nn.AvgPool2d(2))


class DenseNet(nn.Module):
    def __init__(self, slojevi_po_bloku=(4, 8, 12, 8), rast=16, c0=32):
        super().__init__()
        self.ulaz = nn.Sequential(
            nn.Conv2d(1, c0, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(c0), nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),                    # 224 -> 56
        )
        dijelovi, c = [], c0
        for i, n in enumerate(slojevi_po_bloku):
            for _ in range(n):
                dijelovi.append(GustiSloj(c, rast))
                c += rast
            if i < len(slojevi_po_bloku) - 1:
                dijelovi.append(_prijelaz(c, c // 2))
                c //= 2
        self.znacajke = nn.Sequential(*dijelovi)                    # 56 -> 7, 268 kanala
        self.glava = nn.Sequential(nn.BatchNorm2d(c), nn.ReLU(inplace=True), nn.AdaptiveAvgPool2d(1),
                                   nn.Flatten(), nn.Dropout(0.3), nn.Linear(c, 1))

    def forward(self, x):
        return self.glava(self.znacajke(self.ulaz(x))).squeeze(1)


ARHITEKTURE = {'VGG': VGG, 'ResNet': ResNet, 'DenseNet': DenseNet}

# Broj parametara koji se mogu trenirati (provjerava se prije svakog treniranja)
OCEKIVANI_PARAMETRI = {'VGG': 5_567_073, 'ResNet': 2_796_001, 'DenseNet': 674_421}


def broj_parametara(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def napravi_model(ime):
    model = ARHITEKTURE[ime]()
    n = broj_parametara(model)
    assert n == OCEKIVANI_PARAMETRI[ime], f"{ime}: {n} parametara, očekivano {OCEKIVANI_PARAMETRI[ime]}"
    return model
