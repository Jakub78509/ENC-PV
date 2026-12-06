"""Příznaky jednotlivých mincí: průměr v mm a barva uprostřed a na okraji."""

import cv2
import numpy as np
import pandas as pd

from coins import COIN_DIAMETERS_MM

FEATURES = ["prumer_mm", "S_stred", "H_stred", "S_okraj", "H_okraj"]


def calibrate(diameters_px, values):
    """Měřítko px/mm: nejmenší čtverce přes počátek, d_px ≈ k · d_mm (známé průměry podle ČNB)."""
    d_px = np.asarray(diameters_px, dtype=float)
    d_mm = np.array([COIN_DIAMETERS_MM[v] for v in values], dtype=float)
    return float((d_px * d_mm).sum() / (d_mm ** 2).sum())


def _ring_mask(shape, x, y, r, inner, outer):
    mask = np.zeros(shape, np.uint8)
    cv2.circle(mask, (int(round(x)), int(round(y))), int(outer * r), 1, -1)
    if inner > 0:
        cv2.circle(mask, (int(round(x)), int(round(y))), int(inner * r), 0, -1)
    return mask > 0


def _dense_outline(contour):
    """Body obrysu po jednom pixelu (konvexní obal má body jen v rozích, tětiva by měla jen dva)."""
    x, y, w, h = cv2.boundingRect(contour)
    canvas = np.zeros((h + 2, w + 2), np.uint8)
    cv2.drawContours(canvas, [contour - [x - 1, y - 1]], -1, 255, -1)
    found, _ = cv2.findContours(canvas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return max(found, key=len).reshape(-1, 2).astype(float) + [x - 1, y - 1]


def _circle_lsq(p):
    """Kružnice nejmenšími čtverci (Kåsa): x² + y² = 2ax + 2by + c."""
    A = np.column_stack([2 * p[:, 0], 2 * p[:, 1], np.ones(len(p))])
    (a, b, c), *_ = np.linalg.lstsq(A, (p ** 2).sum(axis=1), rcond=None)
    return a, b, np.sqrt(max(c + a * a + b * b, 0.0))


def arc_circle(contour, tol=2.0, iters=80, seed=0):
    """Kružnice proložená nejdelším kusem obrysu, který kružnici odpovídá (RANSAC).

    Vrací (cx, cy, r, podíl bodů obrysu na kružnici, pokrytý úhel 0–1, největší zanoření obrysu
    dovnitř kružnice v px). Tětiva (stín nebo odlesk minci ukrojí) i výběžek (kus sousední mince)
    jsou odlehlé body; tětiva leží uvnitř kružnice, výběžek vně.
    """
    p = _dense_outline(contour)
    if len(p) < 10:
        return None
    rng = np.random.default_rng(seed)
    best, best_in = None, None
    for _ in range(iters):
        s = p[rng.choice(len(p), 3, replace=False)]
        (x1, y1), (x2, y2), (x3, y3) = s
        d = 2 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
        if abs(d) < 1e-6:
            continue
        ux = ((x1**2 + y1**2) * (y2 - y3) + (x2**2 + y2**2) * (y3 - y1) + (x3**2 + y3**2) * (y1 - y2)) / d
        uy = ((x1**2 + y1**2) * (x3 - x2) + (x2**2 + y2**2) * (x1 - x3) + (x3**2 + y3**2) * (x2 - x1)) / d
        r = np.hypot(x1 - ux, y1 - uy)
        inl = np.abs(np.hypot(p[:, 0] - ux, p[:, 1] - uy) - r) < tol
        if best_in is None or inl.sum() > best_in.sum():
            best, best_in = (ux, uy, r), inl
    if best is None or best_in.sum() < 10:
        return None
    cx, cy, r = _circle_lsq(p[best_in])
    angles = np.arctan2(p[best_in, 1] - cy, p[best_in, 0] - cx)
    coverage = len(np.unique(((angles + np.pi) / (2 * np.pi) * 36).astype(int) % 36)) / 36
    depth_in = float(r - np.hypot(p[:, 0] - cx, p[:, 1] - cy).min())
    return cx, cy, r, best_in.mean(), coverage, depth_in


def diameter_px(coin, min_cut_px=10, min_coverage=0.45):
    """Průměr = menší osa elipsy proložené konturou.

    Je méně citlivá na výběžky (stín, kus sousední mince po watershedu) než opsaná
    kružnice: rozptyl chyby u dotýkajících se mincí 0,28 mm místo 0,89 mm.

    Ukrojená mince (stín nebo odlesk splyne s podložkou, obal má rovnou tětivu) má ale
    elipsu menší o 1,5–11 mm. Když obrys zajde dovnitř kružnice proložené zachovalým obloukem
    aspoň o min_cut_px (10 px ≈ 2 mm při 4,876 px/mm; neporušené mince v datasetu nejvýš
    0,85 mm), bereme průměr té kružnice. Oblouk musí pokrýt aspoň min_coverage z celého kruhu.
    Neporušené mince mají průměr beze změny, takže platí i klasifikátor naučený na starých
    příznacích. Výběžky ven (kus sousední mince) necháváme na elipse – oblouk tam pomáhal jen někdy.
    """
    (_, _), (a, b), _ = cv2.fitEllipse(coin["contour"])
    d = min(a, b)
    if coin.get("hough"):  # obrys z coins.clumps tvoří jen body skutečné hrany, ukrojený být nemůže
        return d
    fit = arc_circle(coin["contour"])
    if fit is not None:
        _, _, r, _, coverage, depth_in = fit
        if depth_in >= min_cut_px and coverage >= min_coverage and 2 * r > d:
            return 2 * r
    return d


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
    """Přiřadí detekcím hodnotu z ruční anotace (nejbližší střed do max_dist px).

    truth: seznam (x, y, hodnota). Vrací seznam hodnot (None = falešná detekce)
    a počet anotovaných mincí, které detekce nenašla.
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


def frame_features(img_rgb, coins, px_per_mm):
    """Stejné příznaky jako coin_features, ale rychleji pro živý obraz.

    HSV se převádí jednou za snímek a masky středu a mezikruží se kreslí jen do výřezu kolem mince.
    """
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    h, w = hsv.shape[:2]
    rows = []
    for coin in coins:
        cx, cy, r = int(round(coin["x"])), int(round(coin["y"])), coin["r"]
        x0, y0 = max(cx - int(r) - 2, 0), max(cy - int(r) - 2, 0)
        x1, y1 = min(cx + int(r) + 3, w), min(cy + int(r) + 3, h)
        roi = hsv[y0:y1, x0:x1]
        center = _ring_mask(roi.shape[:2], cx - x0, cy - y0, r, 0, 0.5)
        ring = _ring_mask(roi.shape[:2], cx - x0, cy - y0, r, 0.72, 0.92)
        rows.append({
            "prumer_mm": diameter_px(coin) / px_per_mm,
            "S_stred": roi[..., 1][center].mean(),
            "H_stred": roi[..., 0][center].mean(),
            "S_okraj": roi[..., 1][ring].mean(),
            "H_okraj": roi[..., 0][ring].mean(),
            "V_stred": roi[..., 2][center].mean(),
        })
    return pd.DataFrame(rows, columns=FEATURES + ["V_stred"])
