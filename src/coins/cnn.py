"""CNN nad výřezy mincí (krok 08): výřezy, rozdělení dat, augmentace, model."""

import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn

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


# --- augmentace ---
# Pro trénink se vyřízne větší čtverec (32 mm × √2), aby po otočení nebyly v rozích díry,
# a po augmentaci se z něj vezme prostředních 32 mm. Bez augmentace je výsledek stejný jako crop_coin.
AUG_MM = 46.0
AUG_PX = int(round(CROP_PX * AUG_MM / CROP_MM))


def center_crop(img, out_px=CROP_PX):
    """Prostředních out_px × out_px (funguje pro jeden výřez H×W×3 i pole N×H×W×3)."""
    o = (img.shape[-2] - out_px) // 2
    return img[..., o:o + out_px, o:o + out_px, :]


def augment(img, rng, max_shift=4, max_scale=0.03, hue=3, sat=0.15, bright=0.25, contrast=0.2,
            p_blur=0.3, p_noise=0.3):
    """Náhodná úprava výřezu AUG_PX → CROP_PX.

    Otočení o libovolný úhel, posun o pár px, měřítko nejvýš ±3 % (víc by smazalo rozdíl
    mezi 1, 2 a 5 Kč, liší se o 6–8 %). Barva jen mírně: odstín odlišuje 10, 20 a 50 Kč.
    Zrcadlení ne – zrcadlová mince neexistuje.
    """
    c = img.shape[0] / 2
    m = cv2.getRotationMatrix2D((c, c), rng.uniform(0, 360), 1 + rng.uniform(-max_scale, max_scale))
    m[:, 2] += rng.uniform(-max_shift, max_shift, 2)
    out = center_crop(cv2.warpAffine(img, m, img.shape[:2][::-1], flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REFLECT))
    hsv = cv2.cvtColor(out, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-hue, hue)) % 180
    hsv[..., 1] *= 1 + rng.uniform(-sat, sat)
    v = hsv[..., 2] * (1 + rng.uniform(-bright, bright))
    hsv[..., 2] = (v - v.mean()) * (1 + rng.uniform(-contrast, contrast)) + v.mean()
    out = cv2.cvtColor(np.clip(hsv, 0, [179, 255, 255]).astype(np.uint8), cv2.COLOR_HSV2RGB)
    if rng.random() < p_blur:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.5, 1.2))
    if rng.random() < p_noise:
        out = np.clip(out + rng.normal(0, rng.uniform(2, 6), out.shape), 0, 255).astype(np.uint8)
    return out


# --- model a trénink ---
MEAN = np.array([0.485, 0.456, 0.406], np.float32)  # ImageNet, aby šla stejná data i do předtrénované sítě
STD = np.array([0.229, 0.224, 0.225], np.float32)


def get_device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def to_tensor(crops):
    x = (np.asarray(crops, np.float32) / 255 - MEAN) / STD
    return torch.from_numpy(x.transpose(0, 3, 1, 2).copy())


def small_cnn(n_classes=len(CLASSES), width=16, dropout=0.3):
    """4 bloky conv–BN–ReLU–maxpool (96 → 6 px), globální průměr, plně propojená vrstva."""
    layers, c_in = [], 3
    for c_out in [width, 2 * width, 4 * width, 8 * width]:
        layers += [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out),
                   nn.ReLU(inplace=True), nn.MaxPool2d(2)]
        c_in = c_out
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
                         nn.Linear(c_in, n_classes))


def mobilenet(n_classes=len(CLASSES), pretrained=True):
    """MobileNetV3-Small předtrénovaná na ImageNetu, poslední vrstva nahrazená 6 třídami.

    Doladí se celá síť (ne jen poslední vrstva): výřezy mincí se od ImageNetu hodně liší.
    """
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, n_classes)
    return model


def labels_to_idx(values):
    return np.array([CLASSES.index(v) for v in values])


@torch.no_grad()
def predict_proba(model, crops, device=None, batch=256):
    device = device or get_device()
    model.eval().to(device)
    x = to_tensor(crops)
    out = [torch.softmax(model(x[i:i + batch].to(device)), 1).cpu() for i in range(0, len(x), batch)]
    return torch.cat(out).numpy()


def train(model, crops_big, y, val_crops, val_y, epochs=100, patience=15, lr=3e-3, batch=64, seed=0,
          device=None, verbose=False):
    """Trénink s augmentací (každá epocha nové náhodné úpravy) a early stoppingem.

    crops_big: trénovací výřezy AUG_PX (pro augmentaci), val_crops: validační výřezy CROP_PX bez úprav.
    Vrací model s vahami z epochy s nejmenší validační ztrátou a průběh učení.
    """
    device = device or get_device()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    loss_fn = nn.CrossEntropyLoss()
    y_t, val_x = torch.from_numpy(labels_to_idx(y)), to_tensor(val_crops).to(device)
    val_t = torch.from_numpy(labels_to_idx(val_y)).to(device)
    hist, best, best_state, wait = [], np.inf, None, 0
    for ep in range(epochs):
        model.train()
        x = to_tensor([augment(c, rng) for c in crops_big])
        perm = torch.randperm(len(x))
        tot, correct = 0.0, 0
        for i in range(0, len(x), batch):
            idx = perm[i:i + batch]
            if len(idx) < 2:
                continue
            xb, yb = x[idx].to(device), y_t[idx].to(device)
            opt.zero_grad()
            out = model(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
            correct += (out.argmax(1) == yb).sum().item()
        sched.step()
        model.eval()
        with torch.no_grad():
            out = model(val_x)
            vl = loss_fn(out, val_t).item()
            va = (out.argmax(1) == val_t).float().mean().item()
        hist.append({"epocha": ep + 1, "train_loss": tot / len(x), "train_acc": correct / len(x),
                     "val_loss": vl, "val_acc": va})
        if verbose:
            print(hist[-1])
        if vl < best:
            best, wait = vl, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model, pd.DataFrame(hist)


# --- srovnání s klasickým řešením ---

def classical_on_images(counter, meta, files, cnn_models=None):
    """Klasický řetězec (CoinCounter: detekce, kNN, pravidla) na celých snímcích.

    Vrací (mince, snímky):
    - mince: jeden řádek na anotovanou minci – hodnota z klasiky (None = detektor ji nenašel),
      skóre kNN pro každou třídu (pro ROC) a pro každý model z cnn_models hodnota CNN
      z výřezu kolem středu, který našel detektor (tj. CNN místo kNN a pravidel);
    - snímky: správný součet, součet klasiky a součty CNN nad detekcemi.
    """
    from coins.features import match_to_truth
    coin_rows, img_rows = [], []
    for f in files:
        img = load_rgb(DATASET_DIR / f)
        truth = meta[meta.soubor == f]
        out = counter.process(img)
        labels, _ = match_to_truth(out, list(zip(truth.x, truth.y, truth.index)))
        knn = counter.model.decision_function(np.array([o["features"][:2] for o in out])) if out else np.empty((0, 6))
        cnn_vals = {}
        for name, m in (cnn_models or {}).items():
            crops = np.array([crop_coin(img, o["x"], o["y"]) for o in out])
            cnn_vals[name] = np.array(CLASSES)[predict_proba(m, crops).argmax(1)] if out else np.array([])
        found = {idx: k for k, idx in enumerate(labels) if idx is not None}
        for idx, row in truth.iterrows():
            k = found.get(idx)
            r = {"index": idx, "soubor": f, "hodnota": row.hodnota,
                 "klasika": out[k]["value"] if k is not None else None}
            r.update({f"knn_{c}": knn[k, j] if k is not None else np.nan for j, c in enumerate(CLASSES)})
            r.update({f"det_{n}": int(v[k]) if k is not None else None for n, v in cnn_vals.items()})
            coin_rows.append(r)
        img_rows.append({"soubor": f, "součet": int(truth.hodnota.sum()),
                         "klasika": sum(o["value"] for o in out),
                         **{n: int(v.sum()) for n, v in cnn_vals.items()},
                         "falešných": sum(lab is None for lab in labels)})
    return pd.DataFrame(coin_rows).set_index("index"), pd.DataFrame(img_rows)
