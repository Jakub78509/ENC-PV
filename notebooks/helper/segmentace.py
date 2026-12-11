"""Původní segmentace prahováním (notebook 03), živý režim používá coins.segment.detect_coins_bg."""

import cv2
import numpy as np

from coins.segment import fill_small_holes


def threshold_hysteresis(v):
    _, high = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, low = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_TRIANGLE)
    _, labels = cv2.connectedComponents(low)
    keep = np.unique(labels[high > 0])
    keep = keep[keep > 0]
    return np.isin(labels, keep).astype(np.uint8) * 255


def clean_mask(mask, ksize=5):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return fill_small_holes(mask)


def segment(v):
    return clean_mask(threshold_hysteresis(v))


def draw_coins(img_rgb, coins, color=(0, 255, 0)):
    vis = img_rgb.copy()
    for i, coin in enumerate(coins):
        center = (int(coin["x"]), int(coin["y"]))
        cv2.circle(vis, center, int(coin["r"]), color, 3)
        cv2.putText(vis, str(i), center, cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
    return vis
