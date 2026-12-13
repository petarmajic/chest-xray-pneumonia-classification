"""Ispisuje LaTeX retke tablica za plan_eksperimenata.tex iz direktorija s rezultatima.

Korištenje (iz 05_kod_2/):  python -m src.tablice results/<hash>
"""

import argparse
from pathlib import Path

import pandas as pd

MODELS = ("VGG", "ResNet", "DenseNet")
PARAMS = {"VGG": "5\\,567\\,587", "ResNet": "2\\,796\\,515", "DenseNet": "674\\,959"}
SUMMARY = ("macro_f1", "macro_auc_ovr", "macro_recall", "macro_specificity")
RECALL = ("recall_bacterial", "recall_viral", "recall_normal")
SPECIFICITY = ("specificity_bacterial", "specificity_viral", "specificity_normal")
TEST_ROWS = [("Makro F1", "macro_f1", "Makro ROC-AUC", "macro_auc_ovr"),
             ("Makro osjetljivost", "macro_recall", "Makro specifičnost", "macro_specificity"),
             ("Osj. bakterijska", "recall_bacterial", "Spec. bakterijska", "specificity_bacterial"),
             ("Osj. virusna", "recall_viral", "Spec. virusna", "specificity_viral"),
             ("Osj. zdrava", "recall_normal", "Spec. zdrava", "specificity_normal")]


def num(x, digits=3):
    return f"{x:.{digits}f}".replace(".", "{,}")


def mean_std(values):
    return f"${num(values.mean())}\\pm{num(values.std())}$"  # pandas std = sample std (ddof=1)


def row(*cells):
    return " & ".join(cells) + " \\\\"


def development(folds):
    method = folds.loc[folds.model == "ResNet", "method"].iloc[0]
    chosen = folds[folds.method == method]
    groups = {name: chosen[chosen.model == name] for name in MODELS}

    print("% Odabir predobrade (VGG): makro F1, osjetljivost virusne")
    for m, d in folds[folds.model == "VGG"].groupby("method"):
        print(row(f"VGG · {m}", mean_std(d.macro_f1), mean_std(d.recall_viral)))
    print(f"% Odabrana predobrada: {method}\n")

    print("% Makro F1 / ROC-AUC / osjetljivost / specifičnost")
    for name, d in groups.items():
        print(row(name, *(mean_std(d[c]) for c in SUMMARY)))
    for title, columns in (("Osjetljivost", RECALL), ("Specifičnost", SPECIFICITY)):
        print(f"\n% {title} po klasi")
        for name, d in groups.items():
            print(row(name, *(mean_std(d[c]) for c in columns)))
    print("\n% Parametri, najbolja epoha, sekunde po epohi")
    for name, d in groups.items():
        print(row(name, PARAMS[name], num(d.epoch.mean(), 1), num(d.seconds_per_epoch.mean(), 1)))
    return method, groups


def hypotheses(epochs, method, groups):
    print("\n% Pomoć za hipoteze (nije tablica iz plana)")
    best = pd.concat(groups.values())[["model", "fold", "epoch"]]
    at_best = epochs[epochs.method == method].merge(best, on=["model", "fold", "epoch"])
    gap = (at_best.valid_loss - at_best.train_loss).groupby(at_best.model).agg(["mean", "std"])
    print("% H1 razlika valid - train gubitka u najboljoj epohi:")
    for name in MODELS:
        print(f"%   {name}: {gap.loc[name, 'mean']:.3f} ± {gap.loc[name, 'std']:.3f}")
    f1 = {name: d.set_index("fold").macro_f1 for name, d in groups.items()}
    print(f"% H2 ResNet > VGG u {(f1['ResNet'] > f1['VGG']).sum()}/5 preklopa")
    print(f"% H3 DenseNet - ResNet, prosjek makro F1: {(f1['DenseNet'] - f1['ResNet']).mean():+.3f}")
    for name, d in groups.items():
        print(f"% H4 {name}: virusna niža od bakterijske u {(d.recall_viral < d.recall_bacterial).sum()}/5 preklopa")


def holdout(directory):
    metrics = directory / "test_metrics.csv"
    if not metrics.exists():
        print("\n% test_metrics.csv još ne postoji (RUN_TEST)")
        return
    t = pd.read_csv(metrics, index_col="metric")
    cell = lambda k: (num(t.score[k]), f"[{num(t.lower_95[k])}; {num(t.upper_95[k])}]")
    print("\n% Izdvojeni test")
    for left, lk, right, rk in TEST_ROWS:
        print(row(left, *cell(lk), right, *cell(rk)))
    matrix = pd.read_csv(directory / "test_confusion.csv", index_col=0)
    print("\n% Matrica zabune")
    for name, r in matrix.iterrows():
        print(row(name, *(str(v) for v in r), str(r.sum())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Mapa s folds.csv, epochs.csv i test_*.csv")
    directory = parser.parse_args().directory
    folds = pd.read_csv(directory / "folds.csv")
    method, groups = development(folds)
    hypotheses(pd.read_csv(directory / "epochs.csv"), method, groups)
    holdout(directory)


if __name__ == "__main__":
    main()
