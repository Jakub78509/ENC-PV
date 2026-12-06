"""Celý řetězec pro jeden snímek: detekce → příznaky → hodnota mince.

Parametry detekce (plochy, jádra) jsou naladěné na dataset z 14. 11.: 1428 px na šířku,
4,876 px/mm. Každý snímek z kamery se proto nejdřív přeškáluje na stejné měřítko px/mm,
aby platily stejné parametry i stejný klasifikátor.
"""

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from coins import COIN_DIAMETERS_MM
from coins.classify import NearestNeighborScores
from coins.features import diameter_px, frame_features
from coins.clumps import detect_with_clumps
from coins.segment import detect_coins_bg as _detect_coins_bg

DATASET_PX_PER_MM = 4.876
TRAIN_SETS = ["samostatne", "mix", "dotyk"]
FEATURES = ["prumer_mm", "S_stred"]
WEIGHTS = (2, 1)  # průměr váží 2× víc než sytost (sytost se mění se světlem a kamerou)
POLY_THR = 0.33  # 11. harmonická obrysu v % (dataset: 1 Kč ≤ 0,25, 2 Kč ≥ 0,35; v hromádce se překrývají)
ROUND_THR = 0.2  # pod tím je obrys jistě kulatý
POLY_Q = 1.8     # … a kolikrát převyšuje sousední harmonické (dotyk sousední mince zvedne všechny)


def is_11gon(f):
    """Jistě jedenáctiúhelník; mezi ROUND_THR a POLY_THR rozhoduje průměr (klasifikátor)."""
    return f["h11"] > POLY_THR and f.get("q11", np.inf) > POLY_Q


def _fit_circle(px, py):
    A = np.column_stack([px, py, np.ones_like(px)])
    sol, *_ = np.linalg.lstsq(A, px**2 + py**2, rcond=None)
    cx, cy = sol[0] / 2, sol[1] / 2
    return cx, cy, np.sqrt(sol[2] + cx**2 + cy**2)


def polygon_strength(img_rgb, x, y, r, k=11, n=360, spectrum=False):
    """Jak moc je obrys mince k-úhelník (2 Kč má 11 hran, 1 Kč je kulatá); nezávisí na měřítku.

    Hrana se hledá na 360 paprscích ze středu; střed se jednou zpřesní kružnicí proloženou hranou
    (posunutý střed by jinak dělal falešné harmonické). Odchylky > 4,5 % (dotyk se sousední mincí)
    se nahradí interpolací a vrátí se amplituda k-té harmonické poloměru v procentech.
    """
    pad, ix, iy = int(r * 1.5), int(x), int(y)
    h, w = img_rgb.shape[:2]
    if r < 5 or ix - pad < 0 or iy - pad < 0 or ix + pad > w or iy + pad > h:
        return np.full(n // 2 + 1, np.nan) if spectrum else np.nan
    v = cv2.cvtColor(img_rgb[iy - pad:iy + pad, ix - pad:ix + pad], cv2.COLOR_RGB2HSV)[..., 2].astype(np.float32)
    v = cv2.GaussianBlur(v, (0, 0), 1.0)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rs = np.linspace(0.75 * r, 1.25 * r, max(int(r), 8))
    cx, cy = pad + (x - ix), pad + (y - iy)
    for it in range(2):
        xs = (cx + np.outer(np.cos(th), rs)).astype(np.float32)
        ys = (cy + np.outer(np.sin(th), rs)).astype(np.float32)
        prof = cv2.remap(v, xs, ys, cv2.INTER_LINEAR)
        edge = rs[np.argmax(-np.diff(prof, axis=1), axis=1)]
        e = edge / np.median(edge)
        good = np.abs(e - 1) <= 0.045
        if it == 0 and good.sum() > n / 3:
            cx, cy, _ = _fit_circle(cx + edge[good] * np.cos(th[good]), cy + edge[good] * np.sin(th[good]))
    bad = ~good
    if bad.mean() < 0.4 and bad.any():
        idx = np.arange(n)
        e[bad] = np.interp(idx[bad], idx[~bad], e[~bad], period=n)
    F = np.abs(np.fft.rfft(e - e.mean())) / n * 2 * 100
    return F if spectrum else float(F[k])


EXTRA = ["h11", "H_stred", "H_okraj", "h13", "q11"]


def detect_coins_bg(img_rgb):
    """Detekce s rozdělením hromádek (coins.clumps) a bez zdvojených mincí: mince leží naplocho, takže dvě detekce se středy blíž než
    0,35 × větší poloměr jsou tatáž mince (záchrana rozpadlých mincí ji někdy vrátí dvakrát)."""
    kept = []
    for c in sorted(detect_with_clumps(img_rgb, _detect_coins_bg), key=lambda c: -c["r"]):
        if len(c["contour"]) < 5:  # fitEllipse potřebuje aspoň 5 bodů obrysu
            th = np.linspace(0, 2 * np.pi, 90, endpoint=False)
            c["contour"] = np.stack([c["x"] + c["r"] * np.cos(th), c["y"] + c["r"] * np.sin(th)], 1).reshape(-1, 1, 2).astype(np.int32)
        if all(np.hypot(c["x"] - k["x"], c["y"] - k["y"]) >= 0.35 * k["r"] for k in kept):
            kept.append(c)
    return kept


def shape_fix(value, f):
    """Oprava hodnot, které se liší hlavně průměrem, když průměr klame (nakloněná kamera, perspektiva).

    1 ↔ 2 Kč podle 11 hran obrysu; 20 Kč podle 13 hran (h13 > 0,25, 10 Kč má nejvýš 0,19); 20 ↔ 50 Kč podle okraje: 50 Kč má měděný mezikruží (odstín okraje
    o ~5 nižší než střed), 20 Kč je celá mosazná (rozdíl < 2,4 v celém datasetu).
    """
    d, h11, dh = f["prumer_mm"], f["h11"], f["H_stred"] - f["H_okraj"]
    if not np.isnan(h11):
        if value == 1 and is_11gon(f):
            return 2
        if value == 5 and d < 22.2 and is_11gon(f):
            return 2
        if value == 2 and h11 < ROUND_THR and d < 21.0:
            return 1
    h13 = f.get("h13", np.nan)
    if value in (10, 50) and f["S_stred"] >= 80 and h13 > 0.25:
        return 20
    if value == 20 and dh > 2.5 and not h13 > 0.25:
        return 50
    if value == 50 and dh < 0.9:
        return 20
    return value


def material_check(row, value, tol_mm=1.6):
    """Ověření, že objekt odpovídá materiálu a rozměru české mince, kterou z něj klasifikátor udělal.

    Vrací seznam důvodů, proč to mince být nemůže (prázdný = v pořádku). Pravidla vycházejí z parametrů
    ČNB: 1, 2, 5 Kč jsou poniklovaná ocel (nízká sytost), 10 Kč pomědená (odstín ~14–16), 20 Kč
    mosazná včetně okraje, průměr se smí lišit nejvýš o tol_mm. Tak se vyřadí např. eura
    (50 centů ≈ 10 Kč velikostí, ale zlatá; 2 € ≈ 20 Kč, ale stříbrný okraj; 5 centů menší).
    Prahy jsou ověřené na datasetu (žádná vyřazená mince) a na snímcích z iPhonu.
    """
    out = []
    if value == 2 and "h11" in row and is_11gon(row):
        tol_mm = 2.0
    if abs(row["prumer_mm"] - COIN_DIAMETERS_MM[value]) > tol_mm:
        out.append("průměr")
    if value in (1, 2, 5) and row["S_stred"] > 95:
        out.append("stříbrná mince má nízkou sytost")
    if value in (10, 20, 50) and row["S_stred"] < 80:
        out.append("zlatá/měděná mince má vysokou sytost")
    if value == 10 and row["H_stred"] > 18:
        out.append("10 Kč je měděná")
    if value == 20 and (row["H_stred"] < 17.5 or row["S_okraj"] < 90):
        out.append("20 Kč je celá mosazná")
    if value == 50 and row["S_okraj"] < 92:
        out.append("50 Kč má měděný okraj (2 € má stříbrný)")
    return out


def train_model(features_csv, k=3, weights=WEIGHTS):
    T = pd.read_csv(features_csv)
    T = T[T.sada.isin(TRAIN_SETS) & T.hodnota.notna()]
    return NearestNeighborScores(k, weights).fit(T[FEATURES], T.hodnota.astype(int))


def load_calibration(path):
    path = Path(path)
    return json.loads(path.read_text())["px_per_mm"] if path.exists() else None


def save_calibration(path, px_per_mm):
    Path(path).write_text(json.dumps({"px_per_mm": round(px_per_mm, 4)}))


def perspective_ratio(xy, ratio, iters=3, tol=0.03, xy_out=None):
    """Rovina poměru naměřený/skutečný průměr přes snímek (nakloněná kamera → vzdálenější mince menší).

    Robustně proloží ratio ≈ a + b·x + c·y; vrací poměr v bodech xy, nebo None, když je mincí málo
    nebo vyjde nesmysl. Mince s chybně určenou hodnotou vypadnou jako odlehlé body.
    """
    if len(ratio) < 5:
        return None
    A = np.column_stack([np.ones(len(xy)), xy])
    inl = np.abs(ratio - np.median(ratio)) < 2 * tol
    for _ in range(iters):
        if inl.sum() < 5:
            return None
        coef, *_ = np.linalg.lstsq(A[inl], ratio[inl], rcond=None)
        pred = A @ coef
        inl = np.abs(ratio - pred) < tol
    if inl.sum() < 5 or pred.min() < 0.85 or pred.max() > 1.15:
        return None
    if xy_out is None:
        return pred
    lo, hi = pred[inl].min(), pred[inl].max()
    return np.clip(np.column_stack([np.ones(len(xy_out)), xy_out]) @ coef, lo, hi)


def anchor_values(X):
    """Mince, jejichž hodnota nezávisí na průměru: 2 Kč podle 11 hran, 10/20/50 Kč podle barvy.
    Vrací jmenovitý průměr (mm) pro kotvy, jinak NaN."""
    nom = np.full(len(X), np.nan)
    for i, (_, f) in enumerate(X.iterrows()):
        dh = f["H_stred"] - f["H_okraj"]
        if f["S_stred"] < 80 and f["h11"] > 0.4 and f["q11"] > POLY_Q:
            nom[i] = COIN_DIAMETERS_MM[2]
        elif f["S_stred"] >= 80 and f["H_stred"] < 17.5 and f["H_okraj"] < 17.5:
            nom[i] = COIN_DIAMETERS_MM[10]
        elif f["S_stred"] >= 80 and f["H_stred"] >= 17.5 and f["S_okraj"] >= 90:
            if f["h13"] > 0.25 or dh < 0.9:
                nom[i] = COIN_DIAMETERS_MM[20]
            elif dh > 2.5 and f["S_okraj"] >= 92:
                nom[i] = COIN_DIAMETERS_MM[50]
    return nom


def anchor_scale(xy, measured, nom):
    """Poměr naměřený/skutečný průměr z kotev; opraví chybnou kalibraci i náklon kamery."""
    a = ~np.isnan(nom)
    if a.sum() < 3:
        return None
    ratio = measured[a] / nom[a]
    plane = perspective_ratio(xy[a], ratio, xy_out=xy) if a.sum() >= 6 else None
    if plane is not None:
        return plane
    med = np.median(ratio)
    if np.mean(np.abs(ratio - med) < 0.04) < 0.6 or not 0.8 < med < 1.25:
        return None
    return np.full(len(xy), med)


class CoinCounter:
    def __init__(self, features_csv, px_per_mm=None, k=3, check_material=True, auto_scale=False):
        self.model = train_model(features_csv, k)
        self.px_per_mm = px_per_mm
        self.auto_scale = auto_scale  # živý režim: px/mm se průběžně dolaďuje podle kotevních mincí
        self.rejected = []
        self._anchor_ratio = None
        self.check_material = check_material

    def scale_for(self, frame):
        """Faktor, kterým se snímek zmenší/zvětší na měřítko datasetu."""
        if self.px_per_mm:
            return DATASET_PX_PER_MM / self.px_per_mm
        return 1428 / frame.shape[1]

    def calibrate(self, frame_rgb, value):
        """Kalibrace z mincí jedné známé hodnoty: px/mm = medián průměru v px / průměr podle ČNB."""
        s = self.scale_for(frame_rgb)
        coins = detect_coins_bg(cv2.resize(frame_rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
        if not coins:
            return None
        d_px = np.median([diameter_px(c) for c in coins]) / s
        self.px_per_mm = d_px / COIN_DIAMETERS_MM[value]
        return self.px_per_mm

    def calibrate_auto(self, frame_rgb, min_coins=4, search=(2.5, 9.0, 0.005), guesses=np.arange(2.5, 9.01, 0.5)):
        """Kalibrace z libovolné směsi mincí.

        1. Hrubý odhad: detekce závisí na měřítku (mince menší než ~19 mm se zahodí jako smetí),
           proto se zkusí několik měřítek a vezme to, při kterém se najde nejvíc mincí.
        2. Jemné doladění: pro každé zkoušené měřítko px/mm se spočítají průměry v mm a vybere se to,
           při kterém mají mince (průměr + sytost) nejmenší vzdálenost k nejbližší třídě klasifikátoru.
           Barva brání tomu, aby se celá sada posunula o jednu hodnotu (průměry mincí jdou po ~7 %).
        """
        counts = []
        for g in guesses:
            s = DATASET_PX_PER_MM / g
            counts.append((len(detect_coins_bg(cv2.resize(frame_rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))), g))
        n_best = max(c for c, _ in counts)
        if n_best < min_coins:
            return None
        self.px_per_mm = float(np.median([g for c, g in counts if c == n_best]))

        for _ in range(2):
            s = self.scale_for(frame_rgb)
            small = cv2.resize(frame_rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            coins = detect_coins_bg(small)
            if len(coins) < min_coins:
                break
            X = frame_features(small, coins, DATASET_PX_PER_MM)
            v_small = cv2.cvtColor(cv2.resize(small, None, fx=0.25, fy=0.25), cv2.COLOR_RGB2HSV)[..., 2]
            X = X[X["V_stred"].values >= np.median(v_small)]  # bez prstenů a jiných tmavých předmětů
            if len(X) < min_coins:
                break
            d_px = X["prumer_mm"].values * DATASET_PX_PER_MM / s
            best = None
            for k in np.arange(*search):
                Xk = X[FEATURES].copy()
                Xk["prumer_mm"] = d_px / k
                cost = self.model.distances(Xk).min(axis=1).mean()
                if best is None or cost < best[0]:
                    best = (cost, k)
            self.px_per_mm = float(best[1])
        for _ in range(3):  # doladění podle mincí, jejichž hodnota nezávisí na průměru (2 Kč, 10/20/50 Kč)
            med = self._anchor_ratio
            self.process(frame_rgb)
            if self._anchor_ratio is None or self._anchor_ratio == med:
                break
            self.px_per_mm *= self._anchor_ratio
        return self.px_per_mm

    def process(self, frame_rgb):
        """Vrátí seznam mincí v souřadnicích původního snímku, každou s hodnotou a skóre.

        Objekty, jejichž střed je tmavší než podložka (prsten, podložka prosvítající dírou),
        se vyřadí jako „není mince“ a uloží se do self.rejected (pro vykreslení).
        V datasetu mají všechny mince střed aspoň 1,13× jasnější než medián jasu snímku.
        """
        self.rejected = []
        self._anchor_ratio = None
        s = self.scale_for(frame_rgb)
        small = cv2.resize(frame_rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s != 1 else frame_rgb
        coins = detect_coins_bg(small)
        if not coins:
            return []
        X = frame_features(small, coins, DATASET_PX_PER_MM)
        v_small = cv2.cvtColor(cv2.resize(small, None, fx=0.25, fy=0.25), cv2.COLOR_RGB2HSV)[..., 2]
        background = float(np.median(v_small))
        is_coin = X["V_stred"].values >= background
        self.rejected = [{"x": c["x"] / s, "y": c["y"] / s, "r": c["r"] / s}
                         for c, ok in zip(coins, is_coin) if not ok]
        coins = [c for c, ok in zip(coins, is_coin) if ok]
        X = X[is_coin]
        if not coins:
            return []
        F = np.array([polygon_strength(small, c["x"], c["y"], d * DATASET_PX_PER_MM / 2, spectrum=True)
                      for c, d in zip(coins, X["prumer_mm"].values)])
        X = X.assign(h11=F[:, 11], h13=np.where(X["S_stred"].values >= 80, F[:, 13], 0.0),
                     q11=F[:, 11] / (np.median(F[:, [8, 9, 10, 12, 13, 14]], axis=1) + 0.02))
        xy = np.array([[c["x"], c["y"]] for c in coins]) / max(small.shape[:2])
        measured = X["prumer_mm"].values.copy()
        ratio = anchor_scale(xy, measured, anchor_values(X))
        self._anchor_ratio = float(np.median(ratio)) if ratio is not None else None
        if ratio is not None and self.auto_scale and self.px_per_mm:
            self.px_per_mm = float(np.clip(self.px_per_mm * self._anchor_ratio ** 0.3, 2.0, 10.0))
        if ratio is not None:
            X = X.assign(prumer_mm=measured / ratio)
            measured = X["prumer_mm"].values.copy()
        values = self._values(X)
        for _ in range(2):
            ratio = perspective_ratio(xy, measured / np.array([COIN_DIAMETERS_MM[v] for v in values]), xy_out=xy)
            if ratio is None:
                break
            X = X.assign(prumer_mm=measured / ratio)
            values = self._values(X)
        scores = self.model.decision_function(X[FEATURES])
        if self.check_material:
            ok = np.array([not material_check(row, v) for (_, row), v in zip(X.iterrows(), values)])
            self.rejected += [{"x": c["x"] / s, "y": c["y"] / s, "r": c["r"] / s}
                              for c, good in zip(coins, ok) if not good]
            coins = [c for c, good in zip(coins, ok) if good]
            X, values, scores = X[ok], values[ok], scores[ok]
        out = []
        for coin, value, score, feats in zip(coins, values, scores, X[FEATURES + EXTRA].values):
            out.append({"x": coin["x"] / s, "y": coin["y"] / s, "r": coin["r"] / s,
                        "value": int(value), "score": float(score.max()),
                        "diameter_mm": float(feats[0]), "features": feats})
        return out

    def _values(self, X):
        values = self.model.predict(X[FEATURES])
        return np.array([shape_fix(int(v), row) for v, (_, row) in zip(values, X.iterrows())])

    def classify(self, features):
        """Hodnota pro jeden vektor příznaků (FEATURES + EXTRA) – pro zprůměrované příznaky stopy."""
        value = int(self.model.predict(pd.DataFrame([features[:len(FEATURES)]], columns=FEATURES))[0])
        if len(features) < len(FEATURES + EXTRA):
            return value
        return shape_fix(value, dict(zip(FEATURES + EXTRA, features)))
