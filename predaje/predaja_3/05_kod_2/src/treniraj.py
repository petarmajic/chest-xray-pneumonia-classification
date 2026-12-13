"""Trenira jednu arhitekturu na pet razvojnih preklopa, neovisno o ostalima.

Rezultati se spremaju u isti direktorij i datoteke kao run_experiments u bilježnici
(<izlaz>/<hash>/<Model>-<metoda>-<preklop>.pt), pa bilježnica kasnije pronalazi
gotove preklope i gradi samo folds.csv i epochs.csv.

Primjeri (iz 05_kod_2/):
    python -m src.treniraj VGG --method stretch
    python -m src.treniraj VGG --method center_crop
    python -m src.treniraj ResNet            # method = pobjednik VGG-a (potrebno svih 10 VGG preklopa)
    python -m src.treniraj DenseNet --method stretch --folds 0 1
"""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from . import modeli, training

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("stretch", "center_crop")


def label_and_group(path):
    """Isto pravilo kao u bilježnici (odjeljak 1)."""
    path = Path(path)
    if path.parent.name == "NORMAL":
        prefix, number = re.fullmatch(r"(NORMAL2-)?IM-(\d+)-\d+(?:-\d+)?", path.stem).groups()
        return "Zdrava", f"{'N2' if prefix else 'N'}-{int(number)}"
    number, cause = re.fullmatch(r"person(\d+)_(bacteria|virus)_\d+(?:_\d+)?", path.stem).groups()
    return {"bacteria": "Bakterijska", "virus": "Virusna"}[cause], f"P{int(number)}"


def development_set():
    """Redovi razvojnog skupa onim redoslijedom koji daje vanjsko spajanje u bilježnici (sortirano po putanji i md5)."""
    split = pd.read_csv(ROOT / "predobrada" / "podjela.csv")
    split[["klasa", "grupa"]] = [label_and_group(p) for p in split.putanja]
    split = split.sort_values(["putanja", "md5"], ignore_index=True)
    return split[split.preklop >= 0][["putanja", "md5", "grupa", "klasa", "preklop"]]


def results_directory(development, output, cfg):
    """Isti potpis kao training.run_experiments, tako da oba zapisuju u isti direktorij."""
    manifest = development[["putanja", "md5", "grupa", "klasa", "preklop"]].to_csv(index=False)
    signature = hashlib.sha256(manifest.encode() + json.dumps(asdict(cfg)).encode()
                               + Path(training.__file__).read_bytes() + Path(modeli.__file__).read_bytes())
    return Path(output) / signature.hexdigest()[:16]


def vgg_winner(directory):
    means = {}
    for method in METHODS:
        paths = [directory / f"VGG-{method}-{fold}.pt" for fold in range(5)]
        missing = [p.name for p in paths if not p.exists()]
        if missing:
            raise SystemExit(f"VGG nije gotov ({', '.join(missing)}). Zadaj --method ručno ili prvo treniraj VGG.")
        means[method] = np.mean([torch.load(p, map_location="cpu", weights_only=True)["metrics"]["macro_f1"]
                                 for p in paths])
    print("VGG prosječni makro F1:", {m: round(v, 4) for m, v in means.items()})
    return max(means, key=means.get)


def show_epochs():
    """Ispisuje jedan redak po epohi. train_fold poziva training.scores jednom po epohi na
    validacijskom preklopu, pa ovo ovijanje dodaje ispis napretka bez izmjene training.py
    (što bi promijenilo hash direktorija s rezultatima)."""
    original = training.scores
    state = {"epoch": 0, "started": perf_counter(), "best": 0.0}

    def scores(target, prediction, proba=None):
        metrics = original(target, prediction, proba)
        now = perf_counter()
        state["epoch"] += 1
        state["best"] = max(state["best"], metrics["macro_f1"])
        print(f"  epoha {state['epoch']:2d}: makro F1 {metrics['macro_f1']:.3f} "
              f"(najbolji {state['best']:.3f}), odziv virusne {metrics['recall_viral']:.3f}, "
              f"{now - state['started']:.0f} s", flush=True)
        state["started"] = now
        return metrics

    def reset():
        state.update(epoch=0, started=perf_counter(), best=0.0)

    training.scores = scores
    return reset


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", choices=list(modeli.MODELS))
    parser.add_argument("--method", choices=METHODS, help="Predobrada; za ResNet/DenseNet zadano je pobjednik VGG-a")
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(5)), choices=range(5))
    parser.add_argument("--data", type=Path, default=Path("chest_xray"), help="Mapa chest_xray s train/val/test")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--device", default=None, help="cuda, mps ili cpu (zadano: cuda ako postoji, inače cpu)")
    args = parser.parse_args()

    cfg = training.Config()
    development = development_set()
    directory = results_directory(development, args.output, cfg)
    directory.mkdir(parents=True, exist_ok=True)
    method = args.method or (vgg_winner(directory) if args.model != "VGG" else None)
    if method is None:
        raise SystemExit("Za VGG zadaj --method stretch ili --method center_crop.")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{args.model} | {method} | preklopi {args.folds} | {device} | {directory}", flush=True)

    folds = development.preklop.to_numpy()
    reset = show_epochs()
    dataset = None
    for fold in args.folds:
        path = directory / f"{args.model}-{method}-{fold}.pt"
        if path.exists():
            print(f"preklop {fold}: već postoji, preskačem", flush=True)
            continue
        if dataset is None:
            dataset = training.load_images(development, args.data, method)
        print(f"preklop {fold}: treniram", flush=True)
        reset()
        result = training.train_fold(args.model, dataset, folds, fold, cfg, device)
        with NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False) as tmp:
            torch.save(result, tmp)
        Path(tmp.name).replace(path)
        h = result["history"]
        print(f"preklop {fold}: najbolja epoha {result['epoch']}/{len(h)}, makro F1 "
              f"{result['metrics']['macro_f1']:.3f}, {np.mean([e['seconds'] for e in h]):.0f} s/epohi", flush=True)


if __name__ == "__main__":
    main()
