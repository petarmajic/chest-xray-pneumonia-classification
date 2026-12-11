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

## ResNet (11. 12. 2026.)

Treniran lokalno na Apple M4 Pro (MPS, bez mješovite preciznosti) s predobradom koju je odabrao VGG:

```
python -m src.treniraj ResNet --method stretch --device mps --data <putanja>/chest_xray
```

| Datoteka | Sadržaj |
|---|---|
| `resnet_folds.csv` | Metrike najbolje epohe po preklopu |
| `resnet_epochs.csv` | Gubitak treninga i validacije, makro F1 i trajanje svake epohe |

Prosjek ± std kroz pet preklopa, uz VGG s istom predobradom:

| | ResNet | VGG |
|---|---|---|
| Makro F1 | 0,786 ± 0,011 | **0,803 ± 0,012** |
| Makro ROC-AUC | 0,908 ± 0,007 | **0,918 ± 0,005** |
| Makro osjetljivost | 0,786 ± 0,012 | **0,807 ± 0,011** |
| Makro specifičnost | 0,889 ± 0,006 | **0,899 ± 0,006** |
| Osjetljivost bakterijska | **0,795** | 0,785 |
| Osjetljivost virusna | 0,647 | **0,701** |
| Osjetljivost zdrava | 0,915 | **0,936** |
| Najbolja epoha | 17,4 | 16,8 |

ResNet ima niži makro F1 od VGG-a u svih pet preklopa (razlika od 0,011 do 0,021), pa hipoteza H2 nije potvrđena. Na preklopu 2 najbolja epoha je 39 od 40, pa ondje treniranje nije stalo zbog strpljenja nego zbog gornje granice epoha. Virusna upala ima nižu osjetljivost od bakterijske u svih pet preklopa (H4).

### Trajanje epohe na istom uređaju

VGG je treniran na M3, a ResNet na M4 Pro, pa `seconds_per_epoch` iz dviju CSV datoteka nije usporediv. Za tablicu trajanja izmjerene su po dvije epohe sve tri mreže na preklopu 0 na M4 Pro (MPS, razvlačenje):

| Mreža | 1. epoha (s) | 2. epoha (s) |
|---|---|---|
| VGG | 29,9 | 27,0 |
| ResNet | 5,5 | 5,3 |
| DenseNet | 19,8 | 15,7 |

### Težine modela

Pet datoteka `ResNet-stretch-*.pt` (ukupno oko 56 MB) dijeli se preko Drivea zajedno s VGG težinama i raspakira u istu mapu `results/c8c677aaa9897335/`.
