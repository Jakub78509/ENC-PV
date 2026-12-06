"""Živé počítání mincí z kamery.

    python live.py                      # kamera 0
    python live.py --source 1           # jiná kamera (iPhone přes Continuity Camera bývá 0 nebo 1)
    python live.py --list               # vypíše dostupné kamery
    python live.py --source video.mov   # místo kamery video

Klávesy: q konec, k kalibrace (z mincí na podložce, aspoň 4, ideálně různé hodnoty), s uloží snímek.
"""

import argparse
import csv
import signal
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from coins.counter import CoinCounter, load_calibration, save_calibration  # noqa: E402
from coins.stabilize import Stabilizer  # noqa: E402

GREEN, YELLOW, WHITE, BLACK = (0, 200, 0), (0, 200, 255), (255, 255, 255), (0, 0, 0)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default="0", help="číslo kamery nebo cesta k videu")
    p.add_argument("--list", action="store_true", help="vypsat dostupné kamery a skončit")
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--calibration", default=str(ROOT / "kalibrace.json"))
    p.add_argument("--calib-value", type=int, default=None,
                   help="kalibrace klávesou k z mincí jen této hodnoty; bez parametru automaticky z libovolné směsi")
    p.add_argument("--record", help="uložit video s popisky (.mp4)")
    p.add_argument("--log", help="uložit součty po snímcích (.csv)")
    p.add_argument("--no-window", action="store_true", help="bez okna (zpracování videa)")
    return p.parse_args()


def read_frame(cap, is_camera, timeout=5.0):
    """Další snímek. Kamera (hlavně iPhone přes Continuity Camera) po otevření chvíli vrací
    prázdné snímky, než se rozběhne, proto to u kamery zkoušíme až `timeout` sekund."""
    ok, frame = cap.read()
    if ok or not is_camera:
        return ok, frame
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        time.sleep(0.05)
        ok, frame = cap.read()
        if ok:
            return ok, frame
    return False, None


def list_cameras(n=5):
    for i in range(n):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ok, frame = read_frame(cap, is_camera=True)
            print(f"kamera {i}: {frame.shape[1]}×{frame.shape[0]}" if ok else f"kamera {i}: otevřená, ale nedává obraz")
        cap.release()


def open_source(args):
    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if isinstance(src, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        sys.exit(f"Zdroj {args.source} nejde otevřít (zkus --list).")
    return cap


def draw(frame_bgr, coins, stab, fps, px_per_mm, rejected=()):
    for c in rejected:
        center, r = (int(c["x"]), int(c["y"])), int(c["r"])
        cv2.circle(frame_bgr, center, r, (0, 0, 255), 3)
        cv2.putText(frame_bgr, "X", (center[0] - 12, center[1] + 12), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    for c in coins:
        cv2.circle(frame_bgr, (int(c["x"]), int(c["y"])), int(c["r"]), (128, 128, 128), 1)
    for t in stab.tracks:
        color = GREEN if t.confirmed else YELLOW
        center = (int(t.x), int(t.y))
        cv2.circle(frame_bgr, center, int(t.r), color, 3)
        label = f"{t.value}"
        size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)[0]
        org = (center[0] - size[0] // 2, center[1] + size[1] // 2)
        cv2.putText(frame_bgr, label, org, cv2.FONT_HERSHEY_SIMPLEX, 1.2, BLACK, 6)
        cv2.putText(frame_bgr, label, org, cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

    text = "merim..." if stab.moving else f"Soucet: {stab.stable_sum} Kc"
    cv2.rectangle(frame_bgr, (10, 10), (430, 75), BLACK, -1)
    cv2.putText(frame_bgr, text, (20, 58), cv2.FONT_HERSHEY_SIMPLEX, 1.4, WHITE, 3)
    info = f"{fps:4.1f} fps | " + (f"{px_per_mm:.2f} px/mm" if px_per_mm else "bez kalibrace (k)")
    cv2.putText(frame_bgr, info, (20, frame_bgr.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)


class SceneCache:
    """Když se scéna od posledního plného zpracování nezměnila, vrátí se minule nalezené mince.

    Mince na stole se většinu času nehýbou; plné zpracování (hlavně dělení hromádek) trvá
    u velké hromádky přes 200 ms, porovnání zmenšených snímků necelou milisekundu. Porovnává se
    s posledním zpracovaným snímkem, takže i pomalá změna se časem projeví. Jednou za max_age
    snímků se pro jistotu zpracuje celý snímek znovu.
    """

    def __init__(self, diff_thr=12, changed=0.002, max_age=30):
        self.diff_thr, self.changed, self.max_age = diff_thr, changed, max_age
        self.reset()

    def reset(self):
        self.sig, self.coins, self.rejected, self.age = None, None, [], 0

    @staticmethod
    def signature(frame_bgr):
        small = cv2.resize(frame_bgr, (160, 90), interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.int16)

    def get(self, frame_bgr):
        sig = self.signature(frame_bgr)
        self.age += 1
        if (self.sig is None or self.age >= self.max_age
                or np.mean(np.abs(sig - self.sig) > self.diff_thr) > self.changed):
            self._pending = sig
            return None
        return self.coins

    def put(self, coins, rejected):
        self.sig, self.coins, self.rejected, self.age = self._pending, coins, rejected, 0


def main():
    args = parse_args()
    if args.list:
        list_cameras()
        return

    counter = CoinCounter(ROOT / "results" / "05_priznaky.csv", load_calibration(args.calibration), auto_scale=True)
    stab = Stabilizer(classify=counter.classify)
    cache = SceneCache()
    cap = open_source(args)
    is_camera = args.source.isdigit()
    writer, fps, frame_no = None, 0.0, 0
    window = "Pocitani minci"

    # tabulka se zapisuje průběžně, aby se neztratila ani při zavření Terminálu
    log_file = open(args.log, "w", newline="") if args.log else None
    log = csv.writer(log_file) if log_file else None
    if log:
        log.writerow(["snimek", "cas_s", "surovy", "stabilni", "minci", "potvrzenych", "pohyb", "px_per_mm"])

    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGHUP, stop)

    try:
        while True:
            ok, frame_bgr = read_frame(cap, is_camera)
            if not ok:
                if frame_no == 0:
                    print(f"Zdroj {args.source} se otevřel, ale nedal žádný snímek. Zkus jinou kameru (--list) "
                          "a povol Terminálu přístup ke kameře (Nastavení systému → Soukromí a zabezpečení → Kamera).")
                break
            raw_bgr = frame_bgr.copy()
            t0 = time.perf_counter()
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            coins = cache.get(frame_bgr)
            if coins is None:
                try:
                    coins = counter.process(frame_rgb)
                except cv2.error as e:  # jeden vadný snímek nesmí shodit celý živý režim
                    print(f"snímek {frame_no} přeskočen: {str(e).strip().splitlines()[-1]}")
                    coins, counter.rejected = [], []
                cache.put(coins, counter.rejected)
            else:
                counter.rejected = cache.rejected
            stable = stab.update(frame_rgb, coins)
            dt = max(time.perf_counter() - t0, 1e-3)
            fps = 0.9 * fps + 0.1 / dt if fps else 1 / dt

            if log:
                log.writerow([frame_no, round(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000, 3),
                              sum(c["value"] for c in coins), stable, len(coins),
                              len(stab.confirmed_tracks()), stab.moving,
                              round(counter.px_per_mm, 3) if counter.px_per_mm else ""])
                log_file.flush()
            frame_no += 1

            draw(frame_bgr, coins, stab, fps, counter.px_per_mm, counter.rejected)
            if args.record:
                if writer is None:
                    h, w = frame_bgr.shape[:2]
                    writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))
                writer.write(frame_bgr)
            if args.no_window:
                continue

            cv2.imshow(window, frame_bgr)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("k"):
                print("kalibruji (pár sekund)...")
                if args.calib_value:
                    px = counter.calibrate(frame_rgb, args.calib_value)
                else:
                    px = counter.calibrate_auto(frame_rgb)
                if px:
                    save_calibration(args.calibration, px)
                    stab = Stabilizer(classify=counter.classify)
                    cache.reset()
                    print(f"kalibrace: {px:.3f} px/mm uložena do {args.calibration}")
                else:
                    print("kalibrace: na podložce je málo mincí (aspoň 4, ideálně různé hodnoty)")
            if key == ord("s"):
                stamp = time.strftime('%H%M%S')
                cv2.imwrite(str(ROOT / "results" / f"07_snimek_{stamp}.jpg"), frame_bgr)
                cv2.imwrite(str(ROOT / "results" / f"07_snimek_{stamp}_cisty.jpg"), raw_bgr)
                print("uloženo", f"results/07_snimek_{stamp}.jpg (+ _cisty.jpg)")
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if writer:
            writer.release()
        if log_file:
            log_file.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
