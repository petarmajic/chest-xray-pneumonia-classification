"""Grupirana unakrsna validacija za tri klasifikatora na 224 px."""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

from . import modeli


CLASSES = ("Bakterijska", "Virusna", "Zdrava")
RECALL = ("recall_bacterial", "recall_viral", "recall_normal")
SPECIFICITY = ("specificity_bacterial", "specificity_viral", "specificity_normal")
SUMMARY = ("macro_f1", "macro_auc_ovr", "macro_recall", "macro_specificity")


@dataclass(frozen=True)
class Config:
    epochs: int = 40
    patience: int = 8
    batch_size: int = 32
    lr: float = 0.001
    seed: int = 42


def preprocess(image, method, crop_fraction=0):
    image = image.convert("L")
    size = (224, 224)
    if method == "stretch":
        return image.resize(size, Image.Resampling.BILINEAR)
    if method == "center_crop":
        crop_fraction = 1
    elif method != "crop_pad" or not 0 <= crop_fraction <= 1:
        raise ValueError(f"Unknown preprocessing: {method}, crop fraction {crop_fraction}")
    w, h = image.size
    dw = round(crop_fraction * max(0, w - h))
    dh = round(crop_fraction * max(0, h - w))
    left, top = dw // 2, dh // 2
    image = image.crop((left, top, left + w - dw, top + h - dh))
    scale = 224 / max(image.size)
    shape = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    canvas = Image.new("L", size)
    canvas.paste(image.resize(shape, Image.Resampling.BILINEAR),
                 ((224 - shape[0]) // 2, (224 - shape[1]) // 2))
    return canvas


def load_images(rows, root, method):
    if method not in ("stretch", "center_crop"):
        raise ValueError(method)
    pixels = np.empty((len(rows), 1, 224, 224), dtype=np.uint8)
    for i, path in enumerate(rows.putanja):
        with Image.open(root / path) as image:
            pixels[i, 0] = np.asarray(preprocess(image, method))
    labels = torch.tensor([CLASSES.index(label) for label in rows.klasa], dtype=torch.long)
    return TensorDataset(torch.from_numpy(pixels), labels)


def scores(target, prediction, proba=None):
    matrix = confusion_matrix(target, prediction, labels=[0, 1, 2])
    positives = matrix.sum(axis=1)
    negatives = matrix.sum() - positives
    tp = matrix.diagonal()
    fp = matrix.sum(axis=0) - tp
    if (positives == 0).any():
        raise ValueError("All three true classes are required for macro evaluation.")
    recall = tp / positives
    specificity = (negatives - fp) / negatives
    macro_f1 = f1_score(target, prediction, labels=[0, 1, 2], average="macro", zero_division=0)
    metrics = {"macro_f1": float(macro_f1), "macro_recall": float(recall.mean()),
               "macro_specificity": float(specificity.mean()), **dict(zip(RECALL, map(float, recall))),
               **dict(zip(SPECIFICITY, map(float, specificity)))}
    if proba is not None:
        metrics["macro_auc_ovr"] = float(roc_auc_score(target, proba, labels=[0, 1, 2], multi_class="ovr", average="macro"))
    return metrics


@torch.inference_mode()
def predict_logits(model, loader, device):
    model.eval()
    batches = []
    for images, _ in loader:
        logits = model(images.to(device, dtype=torch.float32) / 255)
        batches.append(logits.cpu())
    return torch.cat(batches)


def probabilities(model, loader, device):
    return predict_logits(model, loader, device).softmax(dim=1)


def train_fold(name, dataset, folds, fold, cfg, device):
    device = torch.device(device)
    torch.manual_seed(cfg.seed + fold)
    shuffle = torch.Generator().manual_seed(cfg.seed + fold)
    train = np.flatnonzero(folds != fold)
    valid = np.flatnonzero(folds == fold)
    train_loader = DataLoader(Subset(dataset, train), batch_size=cfg.batch_size, shuffle=True, generator=shuffle,
                              drop_last=len(train) % cfg.batch_size == 1)
    valid_loader = DataLoader(Subset(dataset, valid), batch_size=cfg.batch_size)
    labels = dataset.tensors[1]
    counts = labels[train].bincount(minlength=3)
    if not counts.all() or len(valid) == 0 or len(train) < 2:
        raise ValueError("Each fold needs all three training classes and validation images.")
    loss_fn = nn.CrossEntropyLoss(weight=(len(train) / (3 * counts.float())).to(device))
    model = modeli.build_model(name).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best = None
    history = []
    weights = loss_fn.weight.cpu()
    for epoch in range(1, cfg.epochs + 1):
        started = perf_counter()
        total_loss = torch.zeros((), device=device)
        total_weight = torch.zeros((), device=device)
        model.train()
        for images, target in train_loader:
            target = target.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(images.to(device, dtype=torch.float32) / 255)
                loss = loss_fn(logits, target)
            weight = loss_fn.weight[target].sum()
            total_loss += loss.detach() * weight
            total_weight += weight
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        logits = predict_logits(model, valid_loader, device)
        proba = logits.softmax(dim=1)
        metrics = scores(labels[valid], proba.argmax(dim=1), proba)
        history.append({"epoch": epoch, "train_loss": float(total_loss / total_weight),
                        "valid_loss": nn.functional.cross_entropy(logits, labels[valid], weight=weights).item(),
                        "macro_f1": metrics["macro_f1"], "seconds": perf_counter() - started})
        scheduler.step(metrics["macro_f1"])
        if best is None or metrics["macro_f1"] > best["metrics"]["macro_f1"]:
            best = {"epoch": epoch, "metrics": metrics,
                    "state": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}}
        if epoch - best["epoch"] >= cfg.patience:
            break
    best["history"] = history
    return best


def run_experiments(development, root, output, cfg=Config(), device=None):
    if cfg.epochs < 1 or cfg.patience < 1 or cfg.batch_size < 2 or cfg.lr <= 0:
        raise ValueError("Check epochs, patience, batch size and learning rate.")
    folds = development.preklop.to_numpy()
    if (set(folds) != set(range(5)) or not development.md5.is_unique or development.grupa.isna().any()
            or development.groupby("grupa").preklop.nunique().max() != 1):
        raise ValueError("Expected five disjoint development folds with unique images.")
    counts = pd.crosstab(development.preklop, development.klasa)
    if set(counts.columns) != set(CLASSES) or (counts == 0).any().any() or development.klasa.isna().any():
        raise ValueError("Each validation fold must contain all three classes.")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    manifest = development[["putanja", "md5", "grupa", "klasa", "preklop"]].to_csv(index=False)
    signature = hashlib.sha256(manifest.encode() + json.dumps(asdict(cfg)).encode()
                               + Path(__file__).read_bytes() + Path(modeli.__file__).read_bytes())
    directory = Path(output) / signature.hexdigest()[:16]
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    history = []

    def run_model(name, method):
        dataset = None
        for fold in range(5):
            path = directory / f"{name}-{method}-{fold}.pt"
            if path.exists():
                result = torch.load(path, map_location="cpu", weights_only=True)
            else:
                if dataset is None:
                    dataset = load_images(development, root, method)
                result = train_fold(name, dataset, folds, fold, cfg, device)
                with NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False) as tmp:
                    torch.save(result, tmp)
                Path(tmp.name).replace(path)
            run = {"model": name, "method": method, "fold": fold}
            history.extend({**run, **entry} for entry in result["history"])
            seconds = np.mean([entry["seconds"] for entry in result["history"]])
            row = {**run, "epoch": result["epoch"], "seconds_per_epoch": seconds, **result["metrics"]}
            records.append(row)
            print(f"{name} | {method} | fold {fold} | macro F1 {row['macro_f1']:.3f}", flush=True)

    for method in ("stretch", "center_crop"):
        run_model("VGG", method)
    means = pd.DataFrame(records).groupby("method", sort=False).macro_f1.mean()
    chosen = means.idxmax()
    for name in ("ResNet", "DenseNet"):
        run_model(name, chosen)
    results = pd.DataFrame(records)
    with NamedTemporaryFile(mode="w", dir=directory, suffix=".tmp", delete=False) as tmp:
        results.to_csv(tmp, index=False)
    Path(tmp.name).replace(directory / "folds.csv")
    with NamedTemporaryFile(mode="w", dir=directory, suffix=".tmp", delete=False) as tmp:
        pd.DataFrame(history).to_csv(tmp, index=False)
    Path(tmp.name).replace(directory / "epochs.csv")
    return results, chosen, directory


def group_intervals(target, proba, groups, repeats=1000, seed=42):
    groups = pd.Series(groups).reset_index(drop=True)
    if groups.isna().any():
        raise ValueError("Each image needs a group for the bootstrap.")
    members = list(groups.groupby(groups, sort=False).indices.values())
    rng = np.random.default_rng(seed)
    pred = proba.argmax(axis=1)
    samples = []
    for _ in range(repeats):
        indices = np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))])
        if np.unique(target[indices]).size == 3:
            samples.append(scores(target[indices], pred[indices], proba[indices]))
    if not samples:
        raise ValueError("No bootstrap resample contains all three classes.")
    return pd.DataFrame(samples).quantile([0.025, 0.975]).T.set_axis(["lower_95", "upper_95"], axis=1)


def evaluate_holdout(test, root, directory, name, method, batch_size=32, device=None, with_intervals=False):
    if test.empty or not test.preklop.eq(-1).all():
        raise ValueError("Expected the held-out test split.")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dataset = load_images(test, root, method)
    loader = DataLoader(dataset, batch_size=batch_size)
    model = modeli.build_model(name).to(device)
    predictions = []
    for fold in range(5):
        path = directory / f"{name}-{method}-{fold}.pt"
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state"])
        predictions.append(probabilities(model, loader, device))
    proba = torch.stack(predictions).mean(dim=0).numpy()
    pred = proba.argmax(axis=1)
    target = dataset.tensors[1].numpy()
    matrix = confusion_matrix(target, pred, labels=[0, 1, 2])
    metrics = scores(target, pred, proba)
    matrix = pd.DataFrame(matrix, index=CLASSES, columns=CLASSES).rename_axis(index="Stvarna", columns="Predviđena")
    if with_intervals:
        return metrics, matrix, group_intervals(target, proba, test.grupa)
    return metrics, matrix
