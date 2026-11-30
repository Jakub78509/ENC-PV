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
from coins.segment import detect_coins_bg

DATASET_PX_PER_MM = 4.876
TRAIN_SETS = ["samostatne", "mix", "dotyk"]
FEATURES = ["prumer_mm", "S_stred"]
WEIGHTS = (2, 1)  # průměr váží 2× víc než sytost (sytost se mění se světlem a kamerou)


def train_model(features_csv, k=3, weights=WEIGHTS):
    T = pd.read_csv(features_csv)
    T = T[T.sada.isin(TRAIN_SETS) & T.hodnota.notna()]
    return NearestNeighborScores(k, weights).fit(T[FEATURES], T.hodnota.astype(int))


def load_calibration(path):
    path = Path(path)
    return json.loads(path.read_text())["px_per_mm"] if path.exists() else None


def save_calibration(path, px_per_mm):
    Path(path).write_text(json.dumps({"px_per_mm": round(px_per_mm, 4)}))


class CoinCounter:
    def __init__(self, features_csv, px_per_mm=None, k=3):
        self.model = train_model(features_csv, k)
        self.px_per_mm = px_per_mm
        self.rejected = []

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
        return self.px_per_mm

    def process(self, frame_rgb):
        """Vrátí seznam mincí v souřadnicích původního snímku, každou s hodnotou a skóre.

        Objekty, jejichž střed je tmavší než podložka (prsten, podložka prosvítající dírou),
        se vyřadí jako „není mince“ a uloží se do self.rejected (pro vykreslení).
        V datasetu mají všechny mince střed aspoň 1,13× jasnější než medián jasu snímku.
        """
        self.rejected = []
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
        values = self.model.predict(X[FEATURES])
        scores = self.model.decision_function(X[FEATURES])
        out = []
        for coin, value, score, feats in zip(coins, values, scores, X[FEATURES].values):
            out.append({"x": coin["x"] / s, "y": coin["y"] / s, "r": coin["r"] / s,
                        "value": int(value), "score": float(score.max()),
                        "diameter_mm": float(feats[0]), "features": feats})
        return out

    def classify(self, features):
        """Hodnota pro jeden vektor příznaků (průměr, sytost) – pro zprůměrované příznaky stopy."""
        return int(self.model.predict(pd.DataFrame([features], columns=FEATURES))[0])
