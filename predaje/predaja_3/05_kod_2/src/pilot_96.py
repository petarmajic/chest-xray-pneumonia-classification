"""Reproducira pilot predobrade na 96 × 96 koristeći spremljene razvojne preklope."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from sklearn.metrics import f1_score, recall_score


SIZE = 96
# Ime, udio izreza, nasumična dopuna tijekom treniranja, broj validacijskih preklopa.
METHODS = [
    ("Crna dopuna", 0, False, 2),
    ("Nasumična dopuna", 0, True, 5),
    ("Izrez 25 % + dopuna", 0.25, True, 5),
    ("Izrez 50 % + dopuna", 0.50, True, 2),
    ("Izrez 75 % + dopuna", 0.75, True, 2),
    ("Središnji izrez", 1, False, 5),
    ("Razvlačenje", None, False, 5),
]


def class_id(path):
    if path.parent.name == "NORMAL":
        return 2
    return {"bacteria": 0, "virus": 1}[path.stem.split("_")[1]]


def prepare_image(image, crop_fraction):
    image = image.convert("L")
    mask = np.zeros((SIZE, SIZE), dtype=bool)
    if crop_fraction is None:
        return np.asarray(image.resize((SIZE, SIZE), Image.Resampling.BILINEAR)), mask

    width, height = image.size
    dx = round(crop_fraction * max(width - height, 0))
    dy = round(crop_fraction * max(height - width, 0))
    left, top = dx // 2, dy // 2
    image = image.crop((left, top, left + width - dx, top + height - dy))
    width, height = image.size
    longest = max(width, height)
    width = max(1, round(width * SIZE / longest))
    height = max(1, round(height * SIZE / longest))
    left, top = (SIZE - width) // 2, (SIZE - height) // 2
    pixels = np.zeros((SIZE, SIZE), dtype=np.uint8)
    pixels[top:top + height, left:left + width] = image.resize((width, height), Image.Resampling.BILINEAR)
    mask.fill(True)
    mask[top:top + height, left:left + width] = False
    return pixels, mask


def small_cnn():
    layers = []
    for before, after, kernel, stride in [(1, 8, 5, 2), (8, 16, 3, 1), (16, 24, 3, 1)]:
        layers.extend([nn.Conv2d(before, after, kernel, stride=stride, padding=kernel // 2),
                       nn.BatchNorm2d(after), nn.ReLU(), nn.MaxPool2d(2)])
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(), nn.Linear(24 * 9, 3))


@torch.inference_mode()
def predict(model, images, masks, indices, fill):
    model.eval()
    predictions = []
    for batch in indices.split(96):
        x = images[batch].float() / 255
        predictions.append(model(torch.where(masks[batch], fill, x)).argmax(dim=1))
    return torch.cat(predictions)


def run_fold(images, masks, labels, folds, fold, random_padding):
    torch.manual_seed(600 + fold)
    shuffle = torch.Generator().manual_seed(99 + fold)
    shades = torch.Generator().manual_seed(200 + fold)
    train = torch.where(folds != fold)[0]
    valid = torch.where(folds == fold)[0]
    model = small_cnn()
    counts = labels[train].bincount(minlength=3)
    loss_fn = nn.CrossEntropyLoss(weight=len(train) / (3 * counts.float()))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for _ in range(6):
        order = train[torch.randperm(len(train), generator=shuffle)]
        for batch in order.split(64):
            x = images[batch].float() / 255
            if random_padding:
                shade = torch.rand((len(batch), 1, 1, 1), generator=shades)
                x = torch.where(masks[batch], shade, x)
            optimizer.zero_grad()
            loss = loss_fn(model(x), labels[batch])
            loss.backward()
            optimizer.step()

    pred = predict(model, images, masks, valid, 0.0)
    padded = masks[valid].flatten(1).any(dim=1)
    changes = 0
    if padded.any():
        grey = predict(model, images, masks, valid, 192 / 255)
        changes = int((grey[padded] != pred[padded]).sum())
    target = labels[valid]
    return {"preklop": fold, "n": len(valid), "makro_f1": f1_score(target, pred, average="macro"),
            "odziv_virusna": recall_score(target == 1, pred == 1),
            "s_trakom": int(padded.sum()), "promjena_192": changes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, help="Path to chest_xray containing train, val and test")
    parser.add_argument("--output", type=Path, default=Path("pilot_96_reproduced.csv"))
    args = parser.parse_args()
    split_file = Path(__file__).resolve().parents[1] / "predobrada" / "podjela.csv"
    split = pd.read_csv(split_file).query("preklop >= 0")
    paths = [args.images / name for name in split.putanja]
    labels = torch.tensor([class_id(path) for path in paths])
    folds = torch.from_numpy(split.preklop.to_numpy())
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    results = []
    images = np.empty((len(paths), 1, SIZE, SIZE), dtype=np.uint8)
    masks = np.empty_like(images, dtype=bool)
    previous_fraction = -1
    for name, fraction, random_padding, n_folds in METHODS:
        if fraction != previous_fraction:
            for i, path in enumerate(paths):
                with Image.open(path) as image:
                    images[i, 0], masks[i, 0] = prepare_image(image, fraction)
            previous_fraction = fraction
        for fold in range(n_folds):
            metrics = run_fold(torch.from_numpy(images), torch.from_numpy(masks), labels, folds, fold, random_padding)
            results.append({"postupak": name, **metrics})
            print(f"{name}, fold {fold}, macro F1 {metrics['makro_f1']:.3f}", flush=True)
    pd.DataFrame(results).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
