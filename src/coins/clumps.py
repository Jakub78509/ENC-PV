"""Rozdělení hromádek mincí, které watershed nerozdělí: Houghova transformace + hrana na paprscích."""

import cv2, numpy as np
from coins import segment as _seg
from coins.segment import remove_border_blobs

_raw_segment_bg = _seg.segment_bg
_last = {}


def segment_bg(img_rgb, *args, **kwargs):
    """segment_bg s pamětí na poslední snímek: detekce i dělení hromádek ho potřebují oba."""
    key = (img_rgb.shape, hash(img_rgb[::17, ::17].tobytes()), args, tuple(sorted(kwargs.items())))
    if _last.get("key") != key:
        _last["key"], _last["mask"] = key, _raw_segment_bg(img_rgb, *args, **kwargs)
    return _last["mask"].copy()


_seg.segment_bg = segment_bg

R_MIN, R_MAX = 44, 72          # poloměr mince v px při 4,876 px/mm (1 Kč 48,8 … 50 Kč 67)
N_RAYS = 180

def _rays(v, x, y, r0, r1, n=N_RAYS):
    th = np.linspace(0, 2*np.pi, n, endpoint=False)
    rs = np.arange(r0, r1, 0.5)
    xs = (x + np.outer(np.cos(th), rs)).astype(np.float32)
    ys = (y + np.outer(np.sin(th), rs)).astype(np.float32)
    prof = cv2.remap(v, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return th, rs, prof

def edge_radius(v, x, y, r, blocked=None):
    """Hrana mince na paprscích kolem odhadu r; vrací (poloměr, body hrany, podíl paprsků s hranou)."""
    th, rs, prof = _rays(v, x, y, 0.8*r, 1.2*r)
    g = prof[:, :-2] - prof[:, 2:]
    k = np.argmax(g, axis=1); strength = g[np.arange(len(k)), k]
    e = rs[k + 1]
    ok = strength > 12
    if blocked is not None: ok &= ~blocked
    if ok.sum() < 20: return r, None, ok.mean()
    med = np.median(e[ok]); ok &= np.abs(e - med) < 0.06*med
    pts = np.stack([x + e*np.cos(th), y + e*np.sin(th)], 1)[ok]
    return float(np.median(e[ok])), pts, ok.mean()

def blocked_rays(x, y, r, others, n=N_RAYS):
    th = np.linspace(0, 2*np.pi, n, endpoint=False); b = np.zeros(n, bool)
    for o in others:
        d = np.hypot(o["x"]-x, o["y"]-y)
        if d < r + o["r"] + 6:
            a = np.arctan2(o["y"]-y, o["x"]-x)
            half = np.arccos(np.clip((d*d + r*r - (o["r"]+6)**2) / (2*d*r + 1e-6), -1, 1)) + 0.15
            b |= np.abs((th - a + np.pi) % (2*np.pi) - np.pi) < half
    return b

def _residual_coins(vf, filled, acc):
    """Místa hromádky, která žádná přijatá kružnice nepokrývá: mince, kterou Hough netrefil.
    Kružnici dohledáme mřížkou středů a poloměrů podle podílu bodů s hranou směrem ven."""
    cover = np.zeros_like(filled)
    for a in acc:
        cv2.circle(cover, (int(a["x"]), int(a["y"])), int(a["r"]*1.03), 1, -1)
    res = ((filled > 0) & (cover == 0)).astype(np.uint8)
    res = cv2.morphologyEx(res, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    n, lab, st, cen = cv2.connectedComponentsWithStats(res)
    gx = cv2.Sobel(vf, cv2.CV_32F, 1, 0, ksize=3) / 4
    gy = cv2.Sobel(vf, cv2.CV_32F, 0, 1, ksize=3) / 4
    th = np.linspace(0, 2*np.pi, 120, endpoint=False)
    grid = np.array([(dx, dy, r) for dx in range(-15, 16, 3) for dy in range(-15, 16, 3)
                     for r in range(R_MIN, R_MAX+1, 2)], np.float32)
    found = []
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 0.5*np.pi*R_MIN**2:
            continue
        x, y, r = cen[i][0] + grid[:, 0], cen[i][1] + grid[:, 1], grid[:, 2]
        free = np.ones(len(grid), bool)
        for a in acc + found:
            free &= np.hypot(x - a["x"], y - a["y"]) >= 0.85*(r + a["r"])
        if not free.any():
            continue
        px = np.clip((x[:, None] + r[:, None]*np.cos(th)).astype(int), 0, gx.shape[1]-1)
        py = np.clip((y[:, None] + r[:, None]*np.sin(th)).astype(int), 0, gx.shape[0]-1)
        radial = -(gx[py, px]*np.cos(th) + gy[py, px]*np.sin(th))
        score = np.where(free, (radial > 8).mean(axis=1), 0)
        j = int(np.argmax(score))
        if score[j] >= 0.5:
            rr, pts, sup = edge_radius(vf, float(x[j]), float(y[j]), float(r[j]))
            found.append(dict(x=float(x[j]), y=float(y[j]), r=rr, sup=sup))
    return found


def resolve_clump(img_rgb, comp_mask, bbox):
    x0, y0, w, h = bbox; p = R_MAX
    X0, Y0 = max(x0-p, 0), max(y0-p, 0); X1, Y1 = min(x0+w+p, img_rgb.shape[1]), min(y0+h+p, img_rgb.shape[0])
    v = cv2.cvtColor(img_rgb[Y0:Y1, X0:X1], cv2.COLOR_RGB2HSV)[..., 2]
    vb = cv2.GaussianBlur(v, (0, 0), 1.5)
    m = comp_mask[Y0:Y1, X0:X1]
    filled = np.zeros_like(m)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(filled, cnts, -1, 1, -1)
    near = (cv2.distanceTransform(1 - filled, cv2.DIST_L2, 5) <= R_MIN).astype(np.uint8)
    circles = cv2.HoughCircles(vb, cv2.HOUGH_GRADIENT, dp=1, minDist=2*R_MIN*0.8, param1=80, param2=22,
                               minRadius=R_MIN, maxRadius=R_MAX)
    if circles is None: return []
    vf = vb.astype(np.float32); cand = []
    for cx, cy, r in circles[0]:
        if not (0 <= int(cy) < m.shape[0] and 0 <= int(cx) < m.shape[1]): continue
        rr, pts, sup = edge_radius(vf, cx, cy, r)
        # tmavá lesklá mince v masce chybí; když leží mimo obrys hromádky, bereme ji jen s velmi jasnou hranou
        if not near[int(cy), int(cx)] and sup < 0.8: continue
        disk = np.zeros_like(m); cv2.circle(disk, (int(cx), int(cy)), int(r*0.9), 1, -1)
        fill = (filled[disk > 0] > 0).mean()
        if fill < 0.9 and sup < 0.6: continue
        cand.append(dict(x=cx, y=cy, r=rr, sup=sup))
    cand.sort(key=lambda c: -c["sup"])
    acc = []
    for c in cand:
        if c["sup"] < 0.25: continue
        if all(np.hypot(c["x"]-a["x"], c["y"]-a["y"]) >= 0.85*(c["r"]+a["r"]) for a in acc):
            acc.append(c)
    acc += _residual_coins(vf, filled, acc)
    out = []
    for c in acc:
        others = [a for a in acc if a is not c]
        rr, pts, sup = edge_radius(vf, c["x"], c["y"], c["r"], blocked_rays(c["x"], c["y"], c["r"], others))
        cx, cy = c["x"], c["y"]
        if pts is not None and len(pts) < 30:
            pts = None
        if pts is not None:
            A = np.column_stack([pts[:, 0], pts[:, 1], np.ones(len(pts))])
            sol, *_ = np.linalg.lstsq(A, (pts**2).sum(1), rcond=None)
            fx, fy = sol[0]/2, sol[1]/2; fr = np.sqrt(sol[2] + fx*fx + fy*fy)
            if np.hypot(fx-cx, fy-cy) < 0.2*rr and abs(fr-rr) < 0.1*rr:
                cx, cy, rr = fx, fy, fr
        else:
            th = np.linspace(0, 2*np.pi, 90, endpoint=False); pts = np.stack([cx+rr*np.cos(th), cy+rr*np.sin(th)], 1)
        pts = pts + [X0, Y0]
        contour = pts.reshape(-1, 1, 2).astype(np.int32)
        out.append(dict(x=cx+X0, y=cy+Y0, r=rr, area=np.pi*rr*rr, circularity=1.0, contour=contour, hough=True))
    return out

def _border_chains(img_rgb, full, mask, coins, single):
    """Mince ležící celé ve snímku, které se dotýkají řetězu mincí useknutého okrajem snímku
    (remove_border_blobs by zahodil celý řetěz). Bereme jen kružnice celé uvnitř snímku."""
    h, w = full.shape
    rest = ((full > 0) & (mask == 0)).astype(np.uint8)
    n, comp, st, _ = cv2.connectedComponentsWithStats(rest)
    found = []
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 1.6*single:
            continue
        for c in resolve_clump(img_rgb, (comp == i).astype(np.uint8), st[i, :4]):
            inside = c["x"]-c["r"] > 4 and c["y"]-c["r"] > 4 and c["x"]+c["r"] < w-4 and c["y"]+c["r"] < h-4
            if inside and all(np.hypot(c["x"]-o["x"], c["y"]-o["y"]) >= 0.85*(c["r"]+o["r"]) for o in coins + found):
                found.append(c)
    return found


def detect_with_clumps(img_rgb, base_detect, max_d_mm=29.5, px_mm=4.876, min_cov=0.85):
    coins = base_detect(img_rgb)
    full = segment_bg(img_rgb, 50)
    mask = remove_border_blobs(full)
    n, comp, stats, _ = cv2.connectedComponentsWithStats(mask)
    cov = np.zeros(n); big = np.zeros(n, bool); idx = []
    for c in coins:
        i = comp[int(c["y"]), int(c["x"])]
        if i == 0:
            disk = np.zeros(comp.shape, np.uint8); cv2.circle(disk, (int(c["x"]), int(c["y"])), int(c["r"]), 1, -1)
            lab = comp[(disk > 0) & (comp > 0)]
            i = int(np.bincount(lab).argmax()) if len(lab) else 0
        idx.append(i)
        cov[i] += np.pi*c["r"]**2
        if 2*c["r"]/px_mm > max_d_mm: big[i] = True
    single = np.pi*R_MIN**2
    redo = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > 1.6*single and (big[i] or cov[i] < min_cov*stats[i, cv2.CC_STAT_AREA])]
    out = [c for c, i in zip(coins, idx) if i not in redo]
    for i in redo:
        new = resolve_clump(img_rgb, (comp == i).astype(np.uint8), stats[i, :4])
        old = [c for c, j in zip(coins, idx) if j == i]
        out += new if len(new) > len([o for o in old if 2*o["r"]/px_mm <= max_d_mm]) else old
    return out + _border_chains(img_rgb, full, mask, out, single)
