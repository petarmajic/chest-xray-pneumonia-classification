# Predaja 3 — Eksperimenti

**Rok:** 14.12.2026. u 07:00.

## Datoteke za tim 05

| Materijal | Naziv datoteke |
|---|---|
| Izvještaj | `05_izvjestaj_2.pdf` |
| Kod | `05_kod_2.ipynb` ili `05_kod_2.zip` |

### Pokretanje

Otvori [bilježnicu](05_kod_2/05_kod_2.ipynb) u mapi `05_kod_2/`. U Colabu uz nju kopiraj mape `src/` i `predobrada/` u `/content/`. Bilježnica učitava slike iz lokalne mape `chest_xray/` ili ih preuzima s Kagglea.

Za treniranje postavi `RUN_CV = True`. Dovršeni preklopi spremaju se u `OUTPUT`. Za nastavak u idućoj Colab sesiji odaberi mapu na montiranom Driveu. Nakon usporedbe modela postavi `RUN_TEST = True` u ćeliji pod naslovom „Završni test”.

Za tablice iz [plana eksperimenata](../../biljeske/predaja_3/plan_eksperimenata.pdf) koristi `folds.csv` (validacija po preklopu) i `epochs.csv` (gubici i trajanje epohe). Završna ćelija sprema `test_metrics.csv` s procjenama i intervalima te matricu zabune u `test_confusion.csv`.

Bilježnica prikazuje spremljene rezultate pilota na 96 × 96. Za ponavljanje pokusa iz mape `05_kod_2/` pokreni `python src/pilot_96.py /putanja/do/chest_xray`. Skripta koristi razvojne preklope iz `predobrada/podjela.csv` i sprema novu tablicu `pilot_96_reproduced.csv` za usporedbu s izvornom.

## Kontrolni popis

- [ ] Svi materijali pripremljeni su i provjereni prema uputama.
- [ ] Iste datoteke predane su u predviđenu mapu na SharePointu.

## Izvorne upute predmeta

[Upute na FER-u](https://www.fer.unizg.hr/predmet/neumre/projekt)

### 3. termin – Eksperimenti (3 + 5 bodova)

#### Što treba predati?

- drugu verziju izvještaja: [broj_tima]_izvjestaj_2.pdf
- drugu verziju koda: [broj_tima]_kod_2.zip ili [broj_tima]_kod_2.ipynb.

Primjeri naziva: 03_izvjestaj_2.pdf, 03_kod_2.zip ili 03_kod_2.ipynb.

#### 1. Izvještaj

Nadogradite prvu verziju izvještaja opisom provedenih eksperimenata i dosadašnjih rezultata. Eksperimente možete dalje razvijati do konačne predaje, ali već u ovoj fazi trebaju imati jasno definirane ciljeve, način provedbe i prve rezultate.

Za svaki eksperiment trebaju biti jasni:

- pitanje ili hipoteza koju ispituje
- postupak rješavanja, tako da se eksperiment može reproducirati u cjelosti
- dobiveni rezultati

Poželjno je uključiti i neuspjele eksperimente ako su bili važni za razvoj rješenja.

#### 2. Programski kod

Predani kod mora biti nadogradnja prve verzije sa svim eksperimentima provedenim do tog trenutka.
Predlažemo da se relevantni parametri mogu jednostavno mijenjati bez većih izmjena koda. Ovisno o projektu, to mogu biti:

- stopa učenja, veličina batcha i broj epoha
- optimizator
- arhitektura ili parametri modela
- parametri regularizacije
- augmentacija i predobrada podataka

#### Bodovanje

3 grupna boda za kvalitetu predanih materijala i provedenih eksperimenata
5 individualnih bodova za razumijevanje eksperimenata i interpretaciju početnih rezultata
