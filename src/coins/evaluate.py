"""ROC, EER a AUC pro každou hodnotu mince (jedna třída proti ostatním)."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


def eer(fpr, tpr):
    """Equal Error Rate: bod, kde FAR (= FPR) = FRR (= 1 − TPR), interpolovaný mezi body ROC."""
    frr = 1 - tpr
    diff = fpr - frr
    i = np.where(diff >= 0)[0][0]
    if i == 0 or diff[i] == 0:
        return float(fpr[i])
    t = diff[i - 1] / (diff[i - 1] - diff[i])
    return float(fpr[i - 1] + t * (fpr[i] - fpr[i - 1]))


def roc_per_class(y_true, scores, classes):
    """ROC křivky a tabulka EER/AUC po třídách; scores: matice n_vzorků × n_tříd, vyšší = jistější."""
    y_true = np.asarray(y_true)
    curves, rows = {}, []
    for j, c in enumerate(classes):
        positive = y_true == c
        fpr, tpr, _ = roc_curve(positive, scores[:, j])
        curves[c] = (fpr, tpr)
        rows.append({"hodnota": c, "EER": eer(fpr, tpr), "AUC": roc_auc_score(positive, scores[:, j]),
                     "pozitivních": int(positive.sum()), "negativních": int((~positive).sum())})
    return curves, pd.DataFrame(rows).set_index("hodnota")
