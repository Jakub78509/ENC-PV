"""Příznaky pro tabulky z datasetu a párování s anotací (notebooky 05, 08)."""

import cv2
import numpy as np
import pandas as pd

from coins import COIN_DIAMETERS_MM
from coins.features import _ring_mask, diameter_px


def calibrate(diameters_px, values):
    """Měřítko px/mm ze známých průměrů mincí (nejmenší čtverce, d_px ≈ k · d_mm)."""
    d_px = np.asarray(diameters_px, dtype=float)
    d_mm = np.array([COIN_DIAMETERS_MM[v] for v in values], dtype=float)
    return float((d_px * d_mm).sum() / (d_mm ** 2).sum())


def coin_features(img_rgb, coin, px_per_mm):
    """Střed = kruh do 0,5 r, okraj = mezikruží 0,72–0,92 r (u 50 Kč jiný kov než střed)."""
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    x, y, r = coin["x"], coin["y"], coin["r"]
    center = _ring_mask(hsv.shape[:2], x, y, r, 0, 0.5)
    ring = _ring_mask(hsv.shape[:2], x, y, r, 0.72, 0.92)
    return {
        "prumer_mm": diameter_px(coin) / px_per_mm,
        "S_stred": hsv[..., 1][center].mean(),
        "H_stred": hsv[..., 0][center].mean(),
        "S_okraj": hsv[..., 1][ring].mean(),
        "H_okraj": hsv[..., 0][ring].mean(),
    }


def match_to_truth(coins, truth, max_dist=25):
    """Hodnoty z anotace pro detekce (nejbližší střed do max_dist px; None = falešná detekce).

    truth: seznam (x, y, hodnota). Vrací (hodnoty, počet nenalezených mincí).
    """
    free = list(range(len(truth)))
    labels = []
    for c in coins:
        best = min(free, key=lambda i: np.hypot(truth[i][0] - c["x"], truth[i][1] - c["y"]), default=None)
        if best is not None and np.hypot(truth[best][0] - c["x"], truth[best][1] - c["y"]) < max_dist:
            labels.append(truth[best][2])
            free.remove(best)
        else:
            labels.append(None)
    return labels, len(free)


def features_table(images, detections, px_per_mm, truth=None):
    """Tabulka příznaků všech detekovaných mincí; s truth i sloupec 'hodnota' (None = falešná)."""
    rows = []
    for name, coins in detections.items():
        labels = match_to_truth(coins, truth[name])[0] if truth is not None else [None] * len(coins)
        for i, (coin, value) in enumerate(zip(coins, labels)):
            row = {"soubor": name, "id": i, "x": coin["x"], "y": coin["y"]}
            row.update(coin_features(images[name], coin, px_per_mm))
            if truth is not None:
                row["hodnota"] = value
            rows.append(row)
    return pd.DataFrame(rows)
