"""CNN nad výřezy mincí (krok 08): výřezy, rozdělení dat, augmentace, model."""

import numpy as np
import pandas as pd
import cv2

from coins.io import DATASET_DIR, load_rgb

CLASSES = [1, 2, 5, 10, 20, 50]
DATASET_PX_PER_MM = 4.876  # stejné jako v counter.py, tady bez importu celé detekce
CROP_MM = 32.0  # o kus víc než největší mince (50 Kč = 27,5 mm), velikost mince ve výřezu zůstává
CROP_PX = 96


def crop_coin(img_rgb, x, y, px_per_mm=DATASET_PX_PER_MM, crop_mm=CROP_MM, out_px=CROP_PX):
    """Čtverec crop_mm × crop_mm kolem středu mince, zmenšený na out_px.

    Velikost výřezu je fyzická (mm), ne podle poloměru mince, takže 1 Kč zabírá menší
    část výřezu než 50 Kč. Na okraji snímku se doplní opakováním okrajových pixelů.
    """
    side = int(round(crop_mm * px_per_mm))
    patch = cv2.getRectSubPix(img_rgb, (side, side), (float(x), float(y)))
    return cv2.resize(patch, (out_px, out_px), interpolation=cv2.INTER_AREA)


def load_crops(ann_csv=DATASET_DIR / "anotace_mince.csv", px_per_mm=DATASET_PX_PER_MM, **kw):
    """Výřezy všech anotovaných mincí: (tabulka soubor/sada/x/y/hodnota, pole N × out_px × out_px × 3)."""
    meta = pd.read_csv(ann_csv, sep=";")
    meta["sada"] = meta.soubor.str.split("/").str[0]
    crops = np.empty((len(meta), kw.get("out_px", CROP_PX), kw.get("out_px", CROP_PX), 3), np.uint8)
    for f, g in meta.groupby("soubor"):
        img = load_rgb(DATASET_DIR / f)
        for i, row in g.iterrows():
            crops[i] = crop_coin(img, row.x, row.y, px_per_mm, **kw)
    return meta.drop(columns="r_px", errors="ignore"), crops


def split_images(meta, val_frac=0.2, seed=0, train_sets=("samostatne", "mix", "dotyk")):
    """Sloupec 'split' (train/val/test/robust) po snímcích, ne po mincích.

    Validace = část snímků z každé trénovací sady. Ve 'samostatne' je na snímku jen jedna
    hodnota, proto tam bereme jeden snímek od každé hodnoty, aby validace měla všechny třídy.
    Sady test a robust zůstávají celé a na trénink ani ladění se nepoužívají.
    """
    rng = np.random.default_rng(seed)
    images = meta.groupby("soubor", sort=True).agg(sada=("sada", "first"), hodnota=("hodnota", "first"))
    val = []
    for sada in train_sets:
        files = images[images.sada == sada].index.to_numpy()
        if sada == "samostatne":
            val += [rng.choice(g.index.to_numpy()) for _, g in images.loc[files].groupby("hodnota")]
        else:
            val += list(rng.choice(files, max(1, round(val_frac * len(files))), replace=False))
    split = np.where(meta.sada.isin(train_sets), "train", meta.sada)
    split = np.where(meta.soubor.isin(val), "val", split)
    return meta.assign(split=split)


def subsample_train(meta, frac, seed=0):
    """Pro učící křivku: jen část trénovacích snímků (po snímcích, z každé sady stejný podíl)."""
    if frac >= 1:
        return meta
    rng = np.random.default_rng(seed)
    drop = []
    for _, g in meta[meta.split == "train"].groupby("sada"):
        files = g.soubor.unique()
        keep = rng.choice(files, max(1, round(frac * len(files))), replace=False)
        drop += [f for f in files if f not in keep]
    return meta[~meta.soubor.isin(drop)]
