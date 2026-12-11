# Rezultati treniranja

## VGG (10. – 11. 12. 2026.)

Treniran lokalno na Apple M3 (MPS, bez mješovite preciznosti) naredbama:

```
python -m src.treniraj VGG --method stretch
python -m src.treniraj VGG --method center_crop
```

| Datoteka | Sadržaj |
|---|---|
| `vgg_folds.csv` | Metrike najbolje epohe po preklopu (isti stupci kao `folds.csv` iz bilježnice) |
| `vgg_epochs.csv` | Gubitak treninga i validacije, makro F1 i trajanje svake epohe |

Prosjek ± std kroz pet preklopa:

| | Razvlačenje | Središnji izrez |
|---|---|---|
| Makro F1 | **0,803 ± 0,012** | 0,778 ± 0,023 |
| Makro ROC-AUC | **0,918 ± 0,005** | 0,902 ± 0,015 |
| Osjetljivost bakterijska | 0,785 | 0,788 |
| Osjetljivost virusna | **0,701** | 0,628 |
| Osjetljivost zdrava | 0,936 | 0,926 |
| Najbolja epoha | 16,8 | 16,8 |

Odabrana predobrada za ResNet i DenseNet: **razvlačenje** (`--method stretch`).

### Težine modela

`.pt` datoteke (207 MB) nisu u gitu jer GitHub ne prima datoteke veće od 100 MB. Arhiva `05_vgg_tezine.zip` dijeli se preko Drivea. Raspakirati je u `05_kod_2/results/`, tako da nastane `results/c8c677aaa9897335/VGG-*.pt`. Bilježnica i `src/treniraj.py` tada preskaču već istrenirane preklope.

Hash mape `c8c677aaa9897335` ovisi o `training.py`, `modeli.py`, podjeli i postavkama. Ako se te datoteke promijene, rezultati završe u drugoj mapi.
