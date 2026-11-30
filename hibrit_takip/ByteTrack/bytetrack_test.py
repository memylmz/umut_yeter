"""
ByteTrack deneme scripti (Ultralytics YOLO + ByteTrack)

Kurulum:
    pip install ultralytics opencv-python

Örnekler:
    python bytetrack_test.py --model best.pt --source video.mp4
    python bytetrack_test.py --model best.pt --source 0                 # webcam
    python bytetrack_test.py --model best.pt --source video.mp4 --save out.mp4
    python bytetrack_test.py --model best.pt --source video.mp4 --track-buffer 60 --high 0.5
    python bytetrack_test.py --model best.pt --source video.mp4 --tracker botsort   # karşılaştırma

Klavye / fare:
    Sol tık  : tıklanan kutunun ID'sine kilitlen
    c        : kilidi kaldır
    p / boşluk: duraklat / devam
    q / ESC  : çık
"""

import argparse
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


# --------------------------------------------------------------------------- #
# Tracker konfigürasyonu
# --------------------------------------------------------------------------- #
def write_tracker_yaml(args) -> str:
    """Komut satırı parametrelerinden geçici bir tracker yaml dosyası üretir."""
    lines = [
        f"tracker_type: {args.tracker}",
        f"track_high_thresh: {args.high}",     # 1. aşama eşleştirme eşiği
        f"track_low_thresh: {args.low}",       # 2. aşamaya alınacak min skor
        f"new_track_thresh: {args.new}",       # yeni iz açma eşiği
        f"track_buffer: {args.track_buffer}",  # kayıp izi kaç kare bekletelim
        f"match_thresh: {args.match}",         # eşleştirme eşiği (1 - IoU maliyeti)
        "fuse_score: True",
    ]
    if args.tracker == "botsort":
        lines += [
            "gmc_method: sparseOptFlow",       # kamera hareketi telafisi
            "proximity_thresh: 0.5",
            "appearance_thresh: 0.25",
            "with_reid: False",
            "model: auto",
        ]
    path = Path(f"_custom_{args.tracker}.yaml")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


# --------------------------------------------------------------------------- #
# Yardımcılar
# --------------------------------------------------------------------------- #
def id_color(tid: int):
    rng = np.random.default_rng(tid * 7919)
    return tuple(int(c) for c in rng.integers(60, 255, size=3))


class LockState:
    """Fare ile seçilen hedef ID'sini ve kayıp sayacını tutar."""

    def __init__(self):
        self.locked_id = None
        self.lost_frames = 0
        self.click = None
        self.last_boxes = []  # (tid, x1, y1, x2, y2)

    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.click = (x, y)

    def resolve_click(self):
        if self.click is None:
            return
        x, y = self.click
        self.click = None
        # tıklanan noktayı içeren en küçük kutuyu seç
        hits = [(b[3] - b[1]) * (b[4] - b[2]) for b in self.last_boxes]
        best = None
        for b, area in zip(self.last_boxes, hits):
            tid, x1, y1, x2, y2 = b
            if x1 <= x <= x2 and y1 <= y <= y2 and (best is None or area < best[1]):
                best = (tid, area)
        if best:
            self.locked_id = best[0]
            self.lost_frames = 0
            print(f"[LOCK] ID {self.locked_id} hedefine kilitlenildi")


# --------------------------------------------------------------------------- #
# Ana döngü
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="ByteTrack deneme scripti")
    ap.add_argument("--model", default="yolov8n.pt", help="YOLO ağırlıkları (.pt / .engine / .onnx)")
    ap.add_argument("--source", default="0", help="video yolu veya kamera indeksi")
    ap.add_argument("--tracker", default="bytetrack", choices=["bytetrack", "botsort"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--classes", type=int, nargs="*", default=None, help="sadece bu sınıflar")
    ap.add_argument("--device", default=None, help="'0', 'cpu' vb.")
    # ByteTrack parametreleri
    ap.add_argument("--high", type=float, default=0.5, help="track_high_thresh")
    ap.add_argument("--low", type=float, default=0.1, help="track_low_thresh")
    ap.add_argument("--new", type=float, default=0.6, help="new_track_thresh")
    ap.add_argument("--track-buffer", type=int, default=30)
    ap.add_argument("--match", type=float, default=0.8, help="match_thresh")
    # Çıktı
    ap.add_argument("--save", default=None, help="çıktı video yolu (ör. out.mp4)")
    ap.add_argument("--no-show", action="store_true", help="pencere açma (sunucu/Jetson headless)")
    ap.add_argument("--trail", type=int, default=30, help="iz kuyruğu uzunluğu (kare)")
    args = ap.parse_args()

    tracker_cfg = write_tracker_yaml(args)
    model = YOLO(args.model)

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Kaynak açılamadı: {args.source}")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = None
    if args.save:
        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))

    trails = defaultdict(lambda: deque(maxlen=args.trail))
    first_seen, last_seen, seen_count = {}, {}, defaultdict(int)
    lock = LockState()
    win = f"{args.tracker} test"
    if not args.no_show:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(win, lock.on_mouse)

    frame_idx, paused = 0, False
    t_hist = deque(maxlen=30)
    all_times = []

    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1

            t0 = time.perf_counter()
            # ÖNEMLİ: conf <= track_low_thresh olmalı, yoksa düşük skorlu
            # kutular tracker'a hiç ulaşmaz ve ByteTrack'in 2. aşaması boşa gider.
            res = model.track(
                frame,
                persist=True,
                tracker=tracker_cfg,
                conf=args.low,
                imgsz=args.imgsz,
                classes=args.classes,
                device=args.device,
                verbose=False,
            )[0]
            dt = time.perf_counter() - t0
            t_hist.append(dt)
            all_times.append(dt)

            vis = frame.copy()
            lock.last_boxes = []
            locked_visible = False

            if res.boxes is not None and res.boxes.id is not None:
                ids = res.boxes.id.int().cpu().tolist()
                xyxy = res.boxes.xyxy.cpu().numpy().astype(int)
                confs = res.boxes.conf.cpu().tolist()
                clss = res.boxes.cls.int().cpu().tolist()

                for tid, (x1, y1, x2, y2), cf, cl in zip(ids, xyxy, confs, clss):
                    lock.last_boxes.append((tid, x1, y1, x2, y2))
                    first_seen.setdefault(tid, frame_idx)
                    last_seen[tid] = frame_idx
                    seen_count[tid] += 1
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                    trails[tid].append((cx, cy))

                    is_locked = tid == lock.locked_id
                    locked_visible |= is_locked
                    color = (0, 0, 255) if is_locked else id_color(tid)
                    thick = 3 if is_locked else 2

                    cv2.rectangle(vis, (x1, y1), (x2, y2), color, thick)
                    label = f"ID {tid} | {res.names[cl]} {cf:.2f}"
                    cv2.putText(vis, label, (x1, max(15, y1 - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    pts = np.array(trails[tid], dtype=np.int32)
                    if len(pts) > 1:
                        cv2.polylines(vis, [pts], False, color, 2)

                    if is_locked:  # nişangah + merkezden sapma
                        fh, fw = vis.shape[:2]
                        cv2.drawMarker(vis, (cx, cy), color, cv2.MARKER_CROSS, 25, 2)
                        cv2.line(vis, (fw // 2, fh // 2), (cx, cy), color, 1)
                        ex, ey = cx - fw // 2, cy - fh // 2
                        cv2.putText(vis, f"err x:{ex:+d} y:{ey:+d}", (10, 75),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # Kilit durumu
            if lock.locked_id is not None:
                if locked_visible:
                    lock.lost_frames = 0
                    txt, col = f"LOCK ID {lock.locked_id}", (0, 0, 255)
                else:
                    lock.lost_frames += 1
                    txt, col = f"LOST ID {lock.locked_id} ({lock.lost_frames} kare)", (0, 165, 255)
                cv2.putText(vis, txt, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)

            fps = len(t_hist) / max(sum(t_hist), 1e-6)
            cv2.putText(vis, f"{args.tracker} | {fps:.1f} FPS | frame {frame_idx} | toplam ID {len(first_seen)}",
                        (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            if writer:
                writer.write(vis)

        if not args.no_show:
            cv2.imshow(win, vis)
            key = cv2.waitKey(0 if paused else 1) & 0xFF
            lock.resolve_click()
            if key in (ord("q"), 27):
                break
            if key in (ord("p"), ord(" ")):
                paused = not paused
            if key == ord("c"):
                lock.locked_id = None
                print("[LOCK] kilit kaldırıldı")

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    # ------------------------------------------------------------------- #
    # Özet: ID kopmalarını anlamak için kaba istatistik
    # ------------------------------------------------------------------- #
    print("\n========== ÖZET ==========")
    print(f"Tracker       : {args.tracker}")
    print(f"İşlenen kare  : {frame_idx}")
    if all_times:
        print(f"Ortalama FPS  : {len(all_times) / sum(all_times):.1f} (tespit + takip)")
    print(f"Toplam ID     : {len(first_seen)}")
    short = [t for t in first_seen if seen_count[t] < 10]
    print(f"Kısa ömürlü ID (<10 kare): {len(short)}  -> çoksa yanlış tespit veya ID kopması var")
    print("\nEn uzun yaşayan 10 ID (ID: görüldüğü kare / ilk-son kare):")
    for tid in sorted(seen_count, key=seen_count.get, reverse=True)[:10]:
        span = last_seen[tid] - first_seen[tid] + 1
        print(f"  ID {tid:4d}: {seen_count[tid]:5d} kare  [{first_seen[tid]} - {last_seen[tid]}]  "
              f"süreklilik %{100 * seen_count[tid] / span:.0f}")


if __name__ == "__main__":
    main()
