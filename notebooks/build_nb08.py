"""Sestaví notebooks/08_cnn.ipynb.  python notebooks/build_nb08.py && jupyter nbconvert --execute --inplace notebooks/08_cnn.ipynb"""

from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("""# 08 – CNN nad výřezy mincí a srovnání s klasickým řešením

Krok 7 ze zadání: konvoluční síť nad výřezy mincí s augmentací, srovnání s kNN + pravidly podle EER,
potřeby dat, robustnosti a rychlosti. Kód je v `src/coins/cnn.py`.

Natrénované váhy (`models/*.pt`) ani učící křivka se při spuštění znovu nepočítají, pokud už existují
(`PREPOCITAT = True` vše přepočítá; trénink na MPS není deterministický, čísla se pak mírně liší)."""),
    code("""%load_ext autoreload
%autoreload 2

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "notebooks"))
from helper.io import DATASET_DIR, load_rgb
from helper.cnn import (CLASSES, AUG_MM, AUG_PX, load_crops, split_images, subsample_train, augment, small_cnn,
                        mobilenet, train, predict_proba, crop_coin, classical_on_images, get_device)
from coins.counter import CoinCounter, DATASET_PX_PER_MM, FEATURES, WEIGHTS, detect_coins_bg
from coins.classify import NearestNeighborScores
from helper.evaluate import roc_per_class

PREPOCITAT = False
RES, MODELS = ROOT / "results", ROOT / "models"
MODELS.mkdir(exist_ok=True)
print("zařízení:", get_device())"""),

    md("""## Výřezy a rozdělení dat

Čtverec 32 × 32 mm kolem středu z `anotace_mince.csv` (snímky už mají měřítko 4,876 px/mm), zmenšený na 96 px.
Mince se neroztahuje na celý výřez, takže síť vidí její velikost. Rozdělení po snímcích: validace = část snímků
z `samostatne` (jeden snímek od každé hodnoty), `mix` a `dotyk`; `test` a `robust` zůstávají celé."""),
    code("""meta, X = load_crops()
meta = split_images(meta)
_, Xbig = load_crops(crop_mm=AUG_MM, out_px=AUG_PX)
tr, va, te = (meta.split == s for s in ("train", "val", "test"))
display(pd.crosstab(meta.split, meta.hodnota, margins=True))
print(meta.groupby("split").soubor.nunique().to_dict())"""),
    code("""rng = np.random.default_rng(0)
fig, ax = plt.subplots(6, 8, figsize=(12, 9.5))
for r, v in enumerate(CLASSES):
    for c, i in enumerate(rng.choice(np.where(meta.hodnota == v)[0], 8, replace=False)):
        ax[r, c].imshow(X[i]); ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
        ax[r, c].set_title(meta.sada[i], fontsize=8)
    ax[r, 0].set_ylabel(f"{v} Kč", fontsize=12)
plt.tight_layout(); plt.show()"""),

    md("""## Augmentace (jen trénink)

Otočení o libovolný úhel, posun ±4 px, měřítko ±3 % (1, 2 a 5 Kč se liší o 6–8 %), jas ±25 %, kontrast ±20 %,
sytost ±15 %, odstín ±3, rozmazání a šum. Bez zrcadlení. Otáčí se větší výřez (46 mm), aby v rozích nebyly díry."""),
    code("""rng = np.random.default_rng(1)
fig, ax = plt.subplots(3, 7, figsize=(12, 5.6))
for r, i in enumerate([np.where(meta.hodnota == v)[0][3] for v in (1, 10, 50)]):
    ax[r, 0].imshow(X[i]); ax[r, 0].set_title("původní", fontsize=9)
    for c in range(1, 7):
        ax[r, c].imshow(augment(Xbig[i], rng))
    for a in ax[r]: a.axis("off")
plt.tight_layout(); plt.show()"""),

    md("""## Trénink

Malá CNN: 4 bloky conv–BN–ReLU–maxpool (16–128 kanálů), globální průměr, dropout, 98 tis. parametrů.
MobileNetV3-Small: předtrénovaná na ImageNetu, doladěná celá. AdamW, kosinový průběh rychlosti učení,
early stopping na validační ztrátu. Rychlost učení MobileNetV3 (1e-3 proti 3e-4) vybrána na validaci."""),
    code("""def get_model(name, make, lr):
    path = MODELS / f"cnn_{name}.pt"
    if path.exists() and not PREPOCITAT:
        m = make(); m.load_state_dict(torch.load(path)); return m, pd.read_csv(RES / f"08_uceni{'' if name == 'mala' else '_' + name}.csv")
    t = time.time()
    m, hist = train(make(), Xbig[tr], meta.hodnota[tr], X[va], meta.hodnota[va], lr=lr)
    print(f"{name}: {time.time() - t:.0f} s, {len(hist)} epoch")
    torch.save(m.state_dict(), path)
    hist.to_csv(RES / f"08_uceni{'' if name == 'mala' else '_' + name}.csv", index=False)
    return m, hist

small, hist_s = get_model("mala", small_cnn, 3e-3)
mob, hist_m = get_model("mobilenet", lambda: mobilenet(pretrained=PREPOCITAT or not (MODELS / "cnn_mobilenet.pt").exists()), 1e-3)
nets = {"malá CNN": small, "MobileNetV3": mob}

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for a, (name, h) in zip(ax, [("malá CNN", hist_s), ("MobileNetV3", hist_m)]):
    a.plot(h.epocha, h.train_loss, label="trénink"); a.plot(h.epocha, h.val_loss, label="validace")
    a.axvline(h.val_loss.idxmin() + 1, color="gray", ls=":"); a.set_title(f"{name}: val. přesnost {h.val_acc[h.val_loss.idxmin()]:.1%}")
    a.set_xlabel("epocha"); a.set_ylabel("ztráta"); a.legend()
plt.tight_layout(); plt.show()"""),

    md("## Vyhodnocení na testovací sadě (ručně anotované středy)"),
    code("""y = meta.hodnota[te].to_numpy()
tabs = []
fig, ax = plt.subplots(2, 2, figsize=(12, 10))
for k, (name, m) in enumerate(nets.items()):
    p = predict_proba(m, X[te])
    curves, t = roc_per_class(y, p, CLASSES)
    tabs.append(t.assign(model=name))
    for c, (fpr, tpr) in curves.items():
        ax[0, k].plot(fpr, tpr, label=f"{c} Kč (EER {t.EER[c]:.1%}, AUC {t.AUC[c]:.3f})")
    ax[0, k].set_xlim(0, .3); ax[0, k].set_ylim(.7, 1.005); ax[0, k].legend(fontsize=8)
    ax[0, k].set_title(f"{name}: průměrné EER {t.EER.mean():.1%}"); ax[0, k].set_xlabel("FAR"); ax[0, k].set_ylabel("1 − FRR")
    pred = np.array(CLASSES)[p.argmax(1)]
    cm = pd.crosstab(pd.Categorical(y, CLASSES), pd.Categorical(pred, CLASSES), dropna=False).values
    ax[1, k].imshow(cm, cmap="Blues")
    for i in range(6):
        for j in range(6):
            ax[1, k].text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > 25 else "black")
    ax[1, k].set_xticks(range(6), CLASSES); ax[1, k].set_yticks(range(6), CLASSES)
    ax[1, k].set_xlabel("predikce"); ax[1, k].set_ylabel("skutečnost"); ax[1, k].set_title(f"přesnost {(pred == y).mean():.1%}")
plt.tight_layout(); plt.show()
pd.concat([t[["EER", "AUC"]].add_prefix(f"{t.model.iloc[0]} ") for t in tabs] + [tabs[0]["pozitivních"]], axis=1).round(4)"""),

    md("""## Srovnání s klasickým řešením

Celý řetězec na celých snímcích: stejný detektor, hodnotu určí buď kNN + pravidla (`CoinCounter`), nebo CNN
z výřezu kolem středu, který našel detektor. Skóre klasiky pro ROC = skóre kNN (pravidla dávají jen hodnotu).
Snímky se berou z `anotace.csv`, takže součty zahrnují i prázdné podložky (`test_prazdna_*`, správný součet 0)."""),
    code("""cc = CoinCounter(RES / "05_priznaky.csv", DATASET_PX_PER_MM)
ann = pd.read_csv(DATASET_DIR / "anotace.csv", sep=";")
summary, eers, per_img = [], [], {}
for sada in ["test", "robust"]:
    sel = meta.split == sada
    C, I = classical_on_images(cc, meta, ann.soubor[ann.sada == sada], nets)
    per_img[sada] = I
    det = C.klasika.notna()
    _, t = roc_per_class(C.hodnota[det], C.loc[det, [f"knn_{c}" for c in CLASSES]].to_numpy(), CLASSES)
    eers.append(t.assign(model="kNN (klasika)", sada=sada))
    summary.append({"sada": sada, "model": "klasika (kNN + pravidla)", "mincí": len(C), "nalezeno": int(det.sum()),
                    "správně_ze_všech": (C.klasika == C.hodnota).mean(),
                    "správně_z_nalezených": (C.klasika[det] == C.hodnota[det]).mean(),
                    "EER_průměr": t.EER.mean(), "EER_max": t.EER.max(), "AUC_min": t.AUC.min(),
                    "součty_ok": f"{(I.klasika == I['součet']).sum()}/{len(I)}"})
    for name, m in nets.items():
        p = predict_proba(m, X[sel])
        _, t = roc_per_class(meta.hodnota[sel], p, CLASSES)
        eers.append(t.assign(model=name, sada=sada))
        summary.append({"sada": sada, "model": name, "mincí": len(C), "nalezeno": int(det.sum()),
                        "správně_ze_všech": (C[f"det_{name}"] == C.hodnota).mean(),
                        "správně_z_nalezených": (C.loc[det, f"det_{name}"] == C.hodnota[det]).mean(),
                        "správně_anotované_středy": (np.array(CLASSES)[p.argmax(1)] == C.hodnota).mean(),
                        "EER_průměr": t.EER.mean(), "EER_max": t.EER.max(), "AUC_min": t.AUC.min(),
                        "součty_ok": f"{(I[name] == I['součet']).sum()}/{len(I)}"})
S = pd.DataFrame(summary).round(4)
S.to_csv(RES / "08_srovnani.csv", index=False)
pd.concat(eers).reset_index()[["sada", "model", "hodnota", "EER", "AUC", "pozitivních", "negativních"]].round(4).to_csv(
    RES / "08_eer_srovnani.csv", index=False)
S"""),
    code("""display(per_img["test"])
models = S.model.unique(); w = 0.38
fig, ax = plt.subplots(figsize=(8, 4))
for k, sada in enumerate(["test", "robust"]):
    s = S[S.sada == sada].set_index("model").loc[models]
    ax.bar_label(ax.bar(np.arange(3) + (k - .5) * w, s.správně_ze_všech * 100, w, label=f"{sada}: celý řetězec"), fmt="%.0f", fontsize=8)
s = S[S.sada == "robust"].set_index("model").loc[models]
ax.scatter(np.arange(1, 3) + .5 * w, s.správně_anotované_středy[1:] * 100, color="k", marker="_", s=300, zorder=3,
           label="robust: CNN na ručně anotovaných středech")
ax.set_xticks(range(3), models); ax.set_ylabel("správně určených mincí [%]"); ax.set_ylim(0, 105); ax.legend(fontsize=8, loc="lower left")
plt.tight_layout(); plt.show()"""),

    md("""## Potřeba dat

25 / 50 / 100 % trénovacích snímků (z každé sady stejný podíl), 3 opakování s jiným výběrem snímků a seedem.
Validace a test stejné. kNN se učí z příznaků uložených v kroku 05 (bez pravidel podle tvaru)."""),
    code("""path = RES / "08_data.csv"
if path.exists() and not PREPOCITAT:
    D = pd.read_csv(path)
else:
    F = pd.read_csv(RES / "05_priznaky.csv").dropna(subset=["hodnota"])
    Fte, rows = F[F.sada == "test"], []
    for frac in [0.25, 0.5, 1.0]:
        for seed in range(3):
            sub = subsample_train(meta, frac, seed)
            files = sub[sub.split == "train"].soubor.unique()
            sel = meta.soubor.isin(files).to_numpy()
            base = {"podíl": frac, "seed": seed, "snímků": len(files), "mincí": int(sel.sum())}
            Ftr = F[F.soubor.isin(files)]
            knn = NearestNeighborScores(3, WEIGHTS).fit(Ftr[FEATURES], Ftr.hodnota.astype(int))
            _, t = roc_per_class(Fte.hodnota.astype(int), knn.decision_function(Fte[FEATURES]), CLASSES)
            rows.append({"model": "kNN", **base, "EER": t.EER.mean(), "EER_max": t.EER.max(), "AUC_min": t.AUC.min(),
                         "přesnost": (knn.predict(Fte[FEATURES]) == Fte.hodnota).mean()})
            for name, make, lr in [("malá CNN", small_cnn, 3e-3), ("MobileNetV3", mobilenet, 1e-3)]:
                m, _ = train(make(), Xbig[sel], meta.hodnota[sel], X[va], meta.hodnota[va], lr=lr, seed=seed)
                p = predict_proba(m, X[te])
                _, t = roc_per_class(y, p, CLASSES)
                rows.append({"model": name, **base, "EER": t.EER.mean(), "EER_max": t.EER.max(), "AUC_min": t.AUC.min(),
                             "přesnost": (np.array(CLASSES)[p.argmax(1)] == y).mean()})
    D = pd.DataFrame(rows).round(4)
    D.to_csv(path, index=False)
g = D.groupby(["model", "podíl"], sort=False).agg(mincí=("mincí", "mean"), EER=("EER", "mean"), EER_sd=("EER", "std"),
                                                  přesnost=("přesnost", "mean"), přesnost_sd=("přesnost", "std")).reset_index()
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for name, h in g.groupby("model", sort=False):
    ax[0].errorbar(h.mincí, h.EER * 100, h.EER_sd * 100, marker="o", capsize=3, label=name)
    ax[1].errorbar(h.mincí, h.přesnost * 100, h.přesnost_sd * 100, marker="o", capsize=3, label=name)
ax[0].axhline(3, color="gray", ls=":", label="kritérium 3 %"); ax[0].set_ylabel("průměrné EER na testu [%]")
ax[1].set_ylabel("přesnost na testu [%]")
for a in ax: a.set_xlabel("trénovacích mincí (13 / 26 / 54 snímků)"); a.legend(); a.grid(alpha=.3)
plt.tight_layout(); plt.show()
g.round(4)"""),

    md("## Rychlost (testovací snímky, ~11,5 mince na snímek)"),
    code("""imgs = [load_rgb(DATASET_DIR / f) for f in meta[te].soubor.unique()]

def bench(fn, n=3):
    fn(); ts = []
    for _ in range(n):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return np.median(ts) / len(imgs) * 1000

dets = [detect_coins_bg(i) for i in imgs]
crops = [np.array([crop_coin(i, c["x"], c["y"]) for c in d]) for i, d in zip(imgs, dets)]
n_coins = sum(len(d) for d in dets)
rows = [("detekce (watershed + Hough)", "CPU", bench(lambda: [detect_coins_bg(i) for i in imgs])),
        ("klasika celkem (detekce + příznaky + kNN + pravidla)", "CPU", bench(lambda: [cc.process(i) for i in imgs])),
        ("výřezy pro CNN", "CPU", bench(lambda: [np.array([crop_coin(i, c["x"], c["y"]) for c in d]) for i, d in zip(imgs, dets)]))]
for name, m in nets.items():
    for dev in ["cpu", "mps"] if torch.backends.mps.is_available() else ["cpu"]:
        d = torch.device(dev)
        rows.append((f"{name} (inference)", dev.upper(), bench(lambda: [predict_proba(m, c, device=d) for c in crops], 5)))
T = pd.DataFrame(rows, columns=["krok", "zařízení", "ms_na_snímek"])
T["ms_na_minci"] = T.ms_na_snímek * len(imgs) / n_coins
T.round(2).to_csv(RES / "08_rychlost.csv", index=False)
T.round(2)"""),

    md("""## Shrnutí

| | test: mince | test: součty | robust: mince (z nalezených) | průměrné EER test | ms/minci |
|---|---|---|---|---|---|
| klasika (kNN + pravidla) | 100 % | 16/16 | 67 % (100 %) | 0,0 % | 1,6 (CPU) |
| malá CNN | 96,3 % | 10/16 | 46 % (68 %) | 1,0 % (2 Kč 5,4 %) | 0,3 (CPU) |
| MobileNetV3 | 97,5 % | 14/16 | 57 % (84 %) | 0,0 % | 0,7 (MPS), 15 (CPU) |

- **EER/AUC:** kritéria (EER ≤ 5 % na třídu, průměr ≤ 3 %, AUC ≥ 0,98) splní kNN i MobileNetV3, malá CNN ne kvůli 2 Kč
  (plete je s 5 Kč). EER 0 % u MobileNetV3 při 3 chybách: každá třída je oddělitelná vlastním prahem,
  rozhodnutí podle nejvyššího skóre ale tři mince zařadí jinam – pro součet rozhoduje přesnost.
- **Prázdná podložka:** na obou prázdných snímcích testu nenajde detektor nic, součet 0 mají všechny tři metody.
- **Malé počty:** v testu je 9 mincí 1 Kč a 14 mincí 2 Kč, jedna chyba = 7–11 % EER. Test byl použit při ladění
  pravidel klasiky, její 100 % je optimistické.
- **Potřeba dat:** kNN se dvěma příznaky má ~99 % už s 13 snímky; CNN potřebují aspoň ~26 snímků
  (MobileNetV3 na 13 snímcích 76 % ± 16 %).
- **Robustnost:** boční světlo zhorší obě metody. Klasice vadí hlavně detektor (15 ze 46 mincí nenalezeno),
  nalezené mince určí správně. CNN se plete i na nalezených (5 ↔ 2 Kč, 10 ↔ 20 Kč) – v trénovacích datech takové
  světlo není a augmentace jasu a barvy ho nenahradí.
- **Rychlost:** detekce ~37 ms na snímek zůstává; místo příznaků a kNN (~18 ms) by malá CNN stála 3 ms
  a MobileNetV3 na MPS 9 ms → ≥ 10 fps splní obě, MobileNetV3 na CPU (170 ms na snímek) ne.

CNN klasické řešení na našich datech nepřekoná: potřebuje víc dat a je citlivější na světlo. Smysl by měla jako
druhý názor pro nejisté mince nebo po doplnění snímků s jiným světlem do tréninku."""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3 (ipykernel)",
                                                                  "language": "python", "name": "python3"}})
nbf.write(nb, Path(__file__).with_name("08_cnn.ipynb"))
