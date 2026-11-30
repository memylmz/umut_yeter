"""CMC + YOLO + Lucas-Kanade + Kalman tek hedef takipçisi.

python cmc_lk_tracker.py --video takip_video.mp4 --out-video sonuc_lk.mp4 --debug-draw





OSTrack gerektirmez; sadece OpenCV + numpy (+ YOLO için ultralytics) yeterlidir.
BoT-SORT / ByteTrack'in fikirlerini tek hedefli avcı drone senaryosuna uyarlar.

Her karede sıra:

  1) KAMERA HAREKETİ TELAFİSİ (CMC)
     Önceki ve şimdiki kare küçültülür, arka planda köşe noktaları bulunur
     (hedefin kutusu maskelenir ki hedefin kendi hareketi karışmasın), noktalar
     ileri-geri Lucas-Kanade ile izlenir, RANSAC ile 2x3 benzerlik (similarity)
     dönüşümü A bulunur. Nokta yoksa (düz gökyüzü) faz korelasyonu ile sadece
     öteleme denenir. Saçma sonuçlar (aşırı ölçek/dönme) reddedilir.

  2) KALMAN TAHMİNİ
     Kalman durumu [cx, cy, w, h, vx, vy, vw, vh] önce A ile yeni kareye taşınır
     (konum, hız ve kovaryans birlikte — BoT-SORT'taki gibi), sonra dt kadar
     ileri tahmin edilir. Böylece Kalman'ın hızı kamera dönüşünü değil hedefin
     kendi hareketini temsil eder. dt zaman damgasından hesaplanır; kare
     düşmeleri doğru şekilde telafi edilir.

  3) LUCAS-KANADE HEDEF TAKİBİ (median-flow)
     Kutunun içindeki noktalar ileri-geri LK ile izlenir. İleri-geri hatası
     yüksek olanlar atılır. Kutunun içine düşmüş ama ARKA PLANLA BİRLİKTE
     hareket eden noktalar (A ile tahmin edilen yere giden noktalar) ayıklanır;
     küçük hedefte kutunun çoğu arka plan olduğu için bu kritik. Kayma = medyan
     yer değiştirme, ölçek = nokta çiftleri arası mesafe oranlarının medyanı.
     Yeterli nokta yoksa NCC şablon eşleştirme yedek olarak devreye girer.

  4) YOLO TESPİTİ
     TAKIP'te her `detect_every` karede bir (LK zayıflarsa hemen) çalışır,
     tercihen tahmin çevresindeki bir kırpıntıda (ROI) — küçük hedefte hem daha
     hızlı hem daha isabetli. ByteTrack tarzı iki aşamalı eşleştirme: önce
     yüksek güvenli tespitler Mahalanobis kapısıyla, bulunamazsa düşük güvenli
     tespitler sadece tahminle IoU'su yeterliyse kabul edilir.

  5) FÜZYON
     LK ve YOLO ölçümleri kaynağına ve kalitesine göre farklı ölçüm gürültüsüyle
     Kalman'a verilir. YOLO eşleşince LK noktaları ve şablon tazelenir (kayma
     birikmez).

  6) DURUM MAKİNESİ
     ARAMA -> ADAY -> TAKIP -> KAYIP -> (TAKIP | ARAMA)
     ADAY'da tutarlılık kontrolü de kamera hareketi telafili yapılır.

Kutu formatı her yerde (x, y, w, h): sol-üst köşe + genişlik/yükseklik, piksel.

Video üzerinde çalıştırma:
    python cmc_lk_tracker.py --video ucus.mp4 --out-video sonuc_lk.mp4 --show
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import logging
import math
import os
import time
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Protocol, Sequence, Tuple

import cv2
import numpy as np

logger = logging.getLogger("cmc_lk_tracker")

Box = Tuple[float, float, float, float]          # (x, y, w, h)
Detection = Tuple[Box, float]                     # (kutu, güven)
Point = Tuple[float, float]

IDENTITY_2x3 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
CHI2_2DOF_99 = 9.21

# Çıktıdaki "method" değerleri: kutuyu o karede ne üretti
M_YOLO = "YOLO"
M_LK = "LK"
M_LK_YOLO = "LK+YOLO"
M_TEMPLATE = "Sablon"
M_KALMAN = "Kalman"


class Detector(Protocol):
    """Tespit modeli arayüzü. Kırpılmış görüntü de verilebilir; koordinatlar o görüntüye göredir."""

    def detect(self, frame_bgr: np.ndarray) -> List[Detection]:
        ...


# ---------------------------------------------------------------------------
# Parametreler
# ---------------------------------------------------------------------------

@dataclass
class CmcLkParams:
    """Tüm ayarlar. Komut satırında --isim-seklinde verilebilir."""

    fps: float = 30.0                 # zaman damgası yoksa dt = 1/fps
    dup_frame_thresh: float = 0.5     # önceki kareyle ort. gri fark bunun altındaysa kare TEKRAR sayılır (0: kapalı)

    # --- Kamera hareketi telafisi ---
    cmc_enabled: bool = True
    cmc_model: str = "similarity"     # "similarity" (öteleme+dönme+ölçek) veya "affine"
    cmc_downscale: float = 0.5        # CMC bu ölçekte hesaplanır (hız için)
    cmc_max_corners: int = 400
    cmc_quality: float = 0.01
    cmc_min_distance: int = 8
    cmc_fb_thresh: float = 1.0        # arka plan noktaları ileri-geri hata eşiği (küçük görüntü px)
    cmc_ransac_thresh: float = 1.5    # RANSAC yeniden izdüşüm eşiği (küçük görüntü px)
    cmc_min_inliers: int = 15
    cmc_target_margin: float = 0.5   # hedef kutusu maskesi, her yöne büyük kenar * bu kadar büyütülür
    cmc_max_scale_change: float = 0.15   # kare başına izin verilen ölçek değişimi
    cmc_max_rotation_deg: float = 10.0   # kare başına izin verilen dönme
    cmc_phase_fallback: bool = True   # nokta yoksa faz korelasyonuyla öteleme
    cmc_phase_min_response: float = 0.1
    cmc_fail_pos_std: float = 10.0    # CMC başarısızsa Kalman konum belirsizliğine eklenir (px)
    # Hedefin kamerayla birlikte mi hareket ettiği (kamera hedefi kadrajda tutuyor) yoksa
    # dünyada mı durduğu bilinmez. Bu yüzden CMC'nin hedefi taşıdığı mesafe kadar belirsizlik eklenir:
    cmc_pos_uncert_rel: float = 0.5   # konum std += kaydırma * bu
    cmc_vel_uncert_rel: float = 0.3   # hız std += (kaydırma / dt) * bu

    # --- YOLO ---
    det_high: float = 0.5             # yüksek güven eşiği (yeni hedef ve 1. aşama eşleştirme)
    det_low: float = 0.15             # düşük güven eşiği (sadece 2. aşama, sıkı kapıyla)
    detect_every: int = 5             # TAKIP'te kaç karede bir YOLO çalışır
    roi_detect: bool = True           # TAKIP'te YOLO'yu tahmin çevresindeki kırpıntıda çalıştır
    roi_scale: float = 6.0            # ROI kenarı = büyük kenar * bu katsayı
    roi_min: int = 320                # ROI kenarı alt sınırı (px)
    det_max_area_ratio: float = 3.0   # tahminle tespit alanı oranı bunu aşarsa eşleşme yok
    det_max_area_ratio_lost: float = 6.0   # KAYIP'ta (hedef görünmezken boyutu çok değişmiş olabilir)
    low_det_iou: float = 0.3          # düşük güvenli tespit için tahminle min IoU

    # --- ADAY doğrulama ---
    confirm_frames: int = 3           # kaç ardışık tutarlı tespitle TAKIP'e geçilir
    confirm_dist: float = 40.0        # ardışık (CMC telafili) merkezler arası maks. mesafe (px)
    confirm_max_miss: int = 1         # aday kaç kare tespitsiz kalabilir

    # --- Kapılama (gating) ---
    gate_chi2: float = CHI2_2DOF_99   # merkez için Mahalanobis kapısı (2 sd, %99)
    gate_min_px: float = 20.0         # kovaryans çok küçülse de bu mesafe kabul edilir
    gate_size_rel: float = 1.0        # ... ya da büyük kenar * bu kadar (hangisi büyükse)
    gate_drift_rel: float = 0.05      # YOLO kapısına, son YOLO'dan beri geçen kare * büyük kenar * bu eklenir
                                      # (LK zamanla kayabilir; YOLO kaymış LK'ya takılıp reddedilmesin)

    # --- LK hedef takibi ---
    lk_win: int = 15                  # LK pencere boyu
    lk_levels: int = 3                # piramit seviyesi
    lk_max_points: int = 60
    lk_min_points: int = 5            # bundan az iyi nokta kalırsa LK başarısız sayılır
    lk_fb_thresh: float = 1.0         # ileri-geri hata eşiği (px)
    lk_bg_sep_thresh: float = 1.5     # noktanın arka plan hareketinden sapması bunu aşarsa "hedef"
    lk_reseed_every: int = 10         # kaç karede bir noktalar yenilenir
    lk_min_quality: float = 0.3       # LK kalitesi bunun altındaysa YOLO hemen çağrılır
    lk_max_scale_step: float = 0.05   # kare başına LK ölçek değişimi sınırı

    # --- Şablon (NCC) yedeği ---
    tm_enabled: bool = True
    tm_min_score: float = 0.75
    tm_max_consecutive: int = 10      # şablon art arda en fazla bu kadar kare kullanılır (arka plana kayma riski)
    tm_search_scale: float = 2.5      # arama penceresi = kutu * bu katsayı
    tm_min_size: int = 6              # bundan küçük şablonla eşleştirme yapılmaz

    # --- Kalman (birimler px ve saniye) ---
    kf_acc_rel: float = 8.0           # konum ivme gürültüsü = büyük kenar * bu (px/s^2)
    kf_acc_min: float = 60.0          # ivme gürültüsü alt sınırı (px/s^2)
    kf_size_acc_rel: float = 1.0      # boyut ivme gürültüsü = büyük kenar * bu
    kf_pos_floor_std: float = 1.0     # kare başına konuma eklenen taban gürültü (px) ...
    kf_pos_floor_rel: float = 0.05    # ... ya da büyük kenar * bu (CMC artığı, paralaks, titreşim)
    kf_coast_vel_decay: float = 0.85  # ölçümsüz (coast) her karede hız bu katsayıyla sönümlenir
    kf_coast_size_vel_decay: float = 0.5   # boyut hızı daha hızlı sönümlenir (görmediğimiz hedef büyümez)
    kf_init_vel_rel: float = 3.0      # başlangıç hız belirsizliği = büyük kenar * bu (px/s)
    r_yolo_pos: float = 0.04          # YOLO merkez ölçüm std'si = büyük kenar * bu
    r_yolo_size: float = 0.08
    r_lk_pos: float = 0.06
    r_lk_size: float = 0.25
    r_tm_pos: float = 0.10

    # --- Takip yönetimi ---
    track_fail_patience: int = 5      # LK ve YOLO art arda bu kadar başarısızsa KAYIP
    max_frames_without_det: int = 60  # YOLO bu kadar kare doğrulamazsa KAYIP (LK kayması riski)
    lost_max_frames: int = 30         # KAYIP'ta en fazla bu kadar kare aranır
    lost_search_rel: float = 0.5      # KAYIP'ta kapı her kare büyük kenar * bu kadar genişler
    min_box_size: float = 3.0
    output_smoothed: bool = True      # True: Kalman kutusu, False: ham ölçüm kutusu


class TrackState(str, Enum):
    ARAMA = "ARAMA"
    ADAY = "ADAY"
    TAKIP = "TAKIP"
    KAYIP = "KAYIP"


# ---------------------------------------------------------------------------
# Geometri yardımcıları
# ---------------------------------------------------------------------------

def box_center(box: Box) -> Point:
    x, y, w, h = box
    return (x + w / 2.0, y + h / 2.0)


def box_size(box: Box) -> float:
    return max(box[2], box[3])


def iou(a: Box, b: Box) -> float:
    ax2, ay2 = a[0] + a[2], a[1] + a[3]
    bx2, by2 = b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def clip_box(box: Box, width: int, height: int) -> Box:
    x, y, w, h = box
    x1 = min(max(x, 0.0), width - 1.0)
    y1 = min(max(y, 0.0), height - 1.0)
    x2 = min(max(x + w, x1 + 1.0), float(width))
    y2 = min(max(y + h, y1 + 1.0), float(height))
    return (x1, y1, x2 - x1, y2 - y1)


def warp_box(box: Box, A: np.ndarray) -> Box:
    """Kutunun merkezini A ile taşır, boyutunu A'nın ölçeğiyle çarpar."""
    cx, cy = box_center(box)
    nx = A[0, 0] * cx + A[0, 1] * cy + A[0, 2]
    ny = A[1, 0] * cx + A[1, 1] * cy + A[1, 2]
    s = math.sqrt(abs(np.linalg.det(A[:, :2])))
    w, h = box[2] * s, box[3] * s
    return (nx - w / 2.0, ny - h / 2.0, w, h)


def to_gray(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return frame
    if frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


# ---------------------------------------------------------------------------
# 1) Kamera hareketi telafisi
# ---------------------------------------------------------------------------

class CameraMotionEstimator:
    """Ardışık iki kare arasındaki arka plan dönüşümünü (2x3, tam çözünürlük) bulur."""

    def __init__(self, p: CmcLkParams) -> None:
        self.p = p
        self.prev_small: Optional[np.ndarray] = None
        self.last_info: dict = {}

    def reset(self) -> None:
        self.prev_small = None

    def estimate(self, gray: np.ndarray, exclude: Sequence[Box] = ()) -> Tuple[np.ndarray, bool]:
        """(A, gecerli) döndürür. A önceki kareden şimdiki kareye nokta taşır.

        exclude: ÖNCEKİ karedeki hareketli nesne kutuları (maskelenir).
        """
        p = self.p
        s = p.cmc_downscale if 0 < p.cmc_downscale < 1 else 1.0
        small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s != 1.0 else gray
        prev, self.prev_small = self.prev_small, small
        self.last_info = {"method": "yok", "inliers": 0}
        if not p.cmc_enabled or prev is None or prev.shape != small.shape:
            return IDENTITY_2x3.copy(), prev is not None or not p.cmc_enabled

        mask = np.full(prev.shape, 255, dtype=np.uint8)
        for b in exclude:
            m = p.cmc_target_margin * box_size(b) + 4.0
            x1, y1 = int((b[0] - m) * s), int((b[1] - m) * s)
            x2, y2 = int(math.ceil((b[0] + b[2] + m) * s)), int(math.ceil((b[1] + b[3] + m) * s))
            mask[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)] = 0

        A_small = self._sparse_flow(prev, small, mask)
        if A_small is None and p.cmc_phase_fallback:
            A_small = self._phase(prev, small)
        if A_small is None:
            return IDENTITY_2x3.copy(), False

        A = A_small.copy()
        A[:, 2] /= s   # küçük görüntüdeki öteleme -> tam çözünürlük
        return A, True

    def _sparse_flow(self, prev: np.ndarray, curr: np.ndarray, mask: np.ndarray) -> Optional[np.ndarray]:
        p = self.p
        pts = cv2.goodFeaturesToTrack(prev, maxCorners=p.cmc_max_corners, qualityLevel=p.cmc_quality,
                                      minDistance=p.cmc_min_distance, mask=mask, blockSize=3)
        if pts is None or len(pts) < p.cmc_min_inliers:
            return None
        lk = dict(winSize=(21, 21), maxLevel=3,
                  criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, curr, pts, None, **lk)
        if nxt is None:
            return None
        back, st_b, _ = cv2.calcOpticalFlowPyrLK(curr, prev, nxt, None, **lk)
        fb = np.linalg.norm((back - pts).reshape(-1, 2), axis=1)
        good = (st.ravel() == 1) & (st_b.ravel() == 1) & (fb < p.cmc_fb_thresh)
        if good.sum() < p.cmc_min_inliers:
            return None
        p0, p1 = pts[good].reshape(-1, 2), nxt[good].reshape(-1, 2)
        estimator = cv2.estimateAffine2D if p.cmc_model == "affine" else cv2.estimateAffinePartial2D
        A, inl = estimator(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=p.cmc_ransac_thresh,
                           maxIters=2000, confidence=0.99)
        n_in = int(inl.sum()) if inl is not None else 0
        if A is None or n_in < p.cmc_min_inliers or not self._plausible(A):
            return None
        self.last_info = {"method": "LK+RANSAC", "inliers": n_in}
        return A.astype(np.float64)

    def _phase(self, prev: np.ndarray, curr: np.ndarray) -> Optional[np.ndarray]:
        (dx, dy), resp = cv2.phaseCorrelate(prev.astype(np.float32), curr.astype(np.float32))
        if resp < self.p.cmc_phase_min_response:
            return None
        self.last_info = {"method": "faz", "inliers": 0, "response": float(resp)}
        return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]])

    def _plausible(self, A: np.ndarray) -> bool:
        R = A[:, :2]
        det = float(np.linalg.det(R))
        if det <= 0:
            return False
        scale = math.sqrt(det)
        rot = math.degrees(math.atan2(R[1, 0], R[0, 0]))
        return abs(scale - 1.0) <= self.p.cmc_max_scale_change and abs(rot) <= self.p.cmc_max_rotation_deg


# ---------------------------------------------------------------------------
# 2) Kalman filtresi (sabit hız, değişken dt, CMC dönüşümü destekli)
# ---------------------------------------------------------------------------

class KalmanBox:
    """Durum x = [cx, cy, w, h, vx, vy, vw, vh] (hızlar px/s)."""

    def __init__(self, p: CmcLkParams) -> None:
        self.p = p
        self.x: Optional[np.ndarray] = None
        self.P: Optional[np.ndarray] = None

    @property
    def initialized(self) -> bool:
        return self.x is not None

    def reset(self) -> None:
        self.x = self.P = None

    def init(self, box: Box, velocity: Optional[Point] = None) -> None:
        cx, cy = box_center(box)
        size = box_size(box)
        vx, vy = velocity if velocity is not None else (0.0, 0.0)
        self.x = np.array([cx, cy, box[2], box[3], vx, vy, 0.0, 0.0], dtype=np.float64)
        sp = max(2.0, 0.05 * size)
        ss = max(2.0, 0.1 * size)
        sv = max(30.0, self.p.kf_init_vel_rel * size)
        svs = max(5.0, 0.5 * size)
        self.P = np.diag([sp, sp, ss, ss, sv, sv, svs, svs]) ** 2

    def box(self) -> Box:
        assert self.x is not None
        cx, cy = self.x[0], self.x[1]
        w, h = max(self.x[2], 1.0), max(self.x[3], 1.0)
        return (cx - w / 2.0, cy - h / 2.0, w, h)

    def velocity(self) -> Point:
        assert self.x is not None
        return (float(self.x[4]), float(self.x[5]))

    def size(self) -> float:
        assert self.x is not None
        return float(max(self.x[2], self.x[3], 1.0))

    def warp(self, A: np.ndarray, valid: bool, dt: float) -> None:
        """Durumu önceki kare koordinatlarından şimdiki kareye taşır (BoT-SORT GMC)."""
        if self.x is None:
            return
        c0 = self.x[0:2].copy()
        # Sadece konum ve hız dönüştürülür. Boyut DÖNÜŞTÜRÜLMEZ: arka planın ölçek
        # değişimi (kamera ileri gidiyor) farklı derinlikteki hedefin boyutunu belirlemez;
        # her kare uygulanırsa kutu birikimli olarak şişer.
        R, t = A[:, :2], A[:, 2]
        T = np.eye(8)
        T[0:2, 0:2] = R
        T[4:6, 4:6] = R
        self.x = T @ self.x
        self.x[0:2] += t
        self.P = T @ self.P @ T.T
        disp = float(np.hypot(*(self.x[0:2] - c0)))
        if disp > 0:
            sp = self.p.cmc_pos_uncert_rel * disp
            sv = self.p.cmc_vel_uncert_rel * disp / max(dt, 1e-3)
            self.P[0, 0] += sp ** 2
            self.P[1, 1] += sp ** 2
            self.P[4, 4] += sv ** 2
            self.P[5, 5] += sv ** 2
        if not valid:
            # Kamera hareketi bilinmiyor: konum belirsizliğini büyüt
            self.P[0, 0] += self.p.cmc_fail_pos_std ** 2
            self.P[1, 1] += self.p.cmc_fail_pos_std ** 2

    def predict(self, dt: float) -> Box:
        assert self.x is not None and self.P is not None
        F = np.eye(8)
        for i in range(4):
            F[i, i + 4] = dt
        size = self.size()
        sa = max(self.p.kf_acc_min, self.p.kf_acc_rel * size)
        ss = max(2.0, self.p.kf_size_acc_rel * size)
        q = np.zeros((8, 8))
        for i, sig in ((0, sa), (1, sa), (2, ss), (3, ss)):
            q[i, i] = dt ** 4 / 4 * sig ** 2
            q[i, i + 4] = q[i + 4, i] = dt ** 3 / 2 * sig ** 2
            q[i + 4, i + 4] = dt ** 2 * sig ** 2
        # Modellenmeyen etkiler (CMC hatası, paralaks) için taban gürültü
        floor = max(self.p.kf_pos_floor_std, self.p.kf_pos_floor_rel * size) ** 2 * dt * self.p.fps
        q[0, 0] += floor
        q[1, 1] += floor
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + q
        self.x[2] = max(self.x[2], 1.0)
        self.x[3] = max(self.x[3], 1.0)
        return self.box()

    def gate(self, box: Box, pos_std: float, extra_px: float = 0.0) -> Tuple[bool, float]:
        """Merkez için kapı kontrolü. (kabul, normalize Mahalanobis^2) döndürür.

        İstatistiksel kapı (Mahalanobis) VEYA piksel tabanlı alt sınır yeterlidir;
        Kalman kovaryansı aşırı güvenli olsa bile gerçek hedef reddedilmez.
        """
        assert self.x is not None and self.P is not None
        cx, cy = box_center(box)
        y = np.array([cx - self.x[0], cy - self.x[1]])
        S = self.P[0:2, 0:2] + np.eye(2) * pos_std ** 2
        d2 = float(y @ np.linalg.solve(S, y))
        dist = float(np.hypot(*y))
        radius = max(self.p.gate_min_px, self.p.gate_size_rel * self.size()) + extra_px
        ok = d2 <= self.p.gate_chi2 or dist <= radius
        return ok, d2 / self.p.gate_chi2

    def damp_velocity(self, factor: float, size_factor: float) -> None:
        """Ölçüm yokken hızı sönümler: eski hızla sonsuza koşmasın, kutu şişmesin."""
        if self.x is not None:
            self.x[4:6] *= factor
            self.x[6:8] *= size_factor

    def relocate(self, box: Box) -> None:
        """Kutuyu ölçüme taşır, hızı korur; konum belirsizliğini başlangıç değerine çeker.

        Büyük bir yenilik (ör. LK kaymışken gelen YOLO) normal update ile verilirse
        Kalman bunu sahte bir hız olarak yorumlar; bunun yerine yeniden konumlandırılır.
        """
        assert self.x is not None and self.P is not None
        vel = self.x[4:8].copy()
        Pv = self.P[4:8, 4:8].copy()
        self.init(box)
        self.x[4:8] = vel
        self.P[4:8, 4:8] = Pv

    def update(self, box: Box, pos_std: float, size_std: float) -> Box:
        assert self.x is not None and self.P is not None
        cx, cy = box_center(box)
        z = np.array([cx, cy, box[2], box[3]])
        H = np.zeros((4, 8))
        H[0:4, 0:4] = np.eye(4)
        R = np.diag([pos_std, pos_std, size_std, size_std]) ** 2
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I_KH = np.eye(8) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T   # Joseph formu: sayısal olarak kararlı
        self.x[2] = max(self.x[2], 1.0)
        self.x[3] = max(self.x[3], 1.0)
        return self.box()


# ---------------------------------------------------------------------------
# 3) Lucas-Kanade hedef takibi (median-flow) + NCC şablon yedeği
# ---------------------------------------------------------------------------

class LKTargetTracker:
    """Hedef kutusundaki noktaları kareden kareye izler."""

    def __init__(self, p: CmcLkParams) -> None:
        self.p = p
        self.points: Optional[np.ndarray] = None   # (N, 1, 2) float32, önceki kare koordinatları
        self.n_seeded = 0
        self.template: Optional[np.ndarray] = None
        self.frames_since_seed = 0
        self.tm_streak = 0
        self.last_method = M_LK

    def reset(self) -> None:
        self.points = None
        self.template = None
        self.n_seeded = 0

    def init(self, gray: np.ndarray, box: Box, refresh_template: bool = True) -> None:
        """Noktaları kutunun içine yeniden ekler; istenirse şablonu tazeler."""
        self.points = self._seed(gray, box)
        self.n_seeded = 0 if self.points is None else len(self.points)
        self.frames_since_seed = 0
        if refresh_template:
            self.tm_streak = 0
            H, W = gray.shape[:2]
            x, y, w, h = (int(round(v)) for v in clip_box(box, W, H))
            if w >= self.p.tm_min_size and h >= self.p.tm_min_size:
                self.template = gray[y:y + h, x:x + w].copy()

    def _seed(self, gray: np.ndarray, box: Box) -> Optional[np.ndarray]:
        H, W = gray.shape[:2]
        x, y, w, h = box
        # Kutu yeterince büyükse kenarlardan %10 içeri gir (kenarlar genelde arka plan)
        if min(w, h) >= 16:
            x, y, w, h = x + 0.1 * w, y + 0.1 * h, 0.8 * w, 0.8 * h
        x1, y1 = max(int(x), 0), max(int(y), 0)
        x2, y2 = min(int(math.ceil(x + w)), W), min(int(math.ceil(y + h)), H)
        if x2 - x1 < 2 or y2 - y1 < 2:
            return None
        roi = gray[y1:y2, x1:x2]
        min_dist = max(2.0, min(x2 - x1, y2 - y1) / 10.0)
        pts = None
        if roi.shape[0] >= 3 and roi.shape[1] >= 3:
            pts = cv2.goodFeaturesToTrack(roi, maxCorners=self.p.lk_max_points, qualityLevel=0.01,
                                          minDistance=min_dist, blockSize=3)
        pts = np.empty((0, 1, 2), np.float32) if pts is None else pts.astype(np.float32)
        if len(pts) < self.p.lk_min_points * 2:
            # Az köşe (küçük hedef / düz yüzey): ızgara noktalarıyla tamamla; kötü olanları
            # ileri-geri kontrolü zaten eler.
            n = 5
            gx, gy = np.meshgrid(np.linspace(0, x2 - x1 - 1, n), np.linspace(0, y2 - y1 - 1, n))
            grid = np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.float32).reshape(-1, 1, 2)
            pts = np.concatenate([pts, grid], axis=0)
        pts[:, 0, 0] += x1
        pts[:, 0, 1] += y1
        return pts

    def track(self, prev_gray: Optional[np.ndarray], gray: np.ndarray, A_bg: np.ndarray,
              pred_box: Box, prev_box: Box) -> Tuple[Optional[Box], float]:
        """(kutu, kalite[0..1]) döndürür; başarısızsa (None, 0).

        prev_box: önceki karedeki kutu (önceki kare koordinatları).
        pred_box: Kalman tahmini (şimdiki kare koordinatları; şablon araması için).
        """
        self.frames_since_seed += 1
        res = self._track_points(prev_gray, gray, A_bg, prev_box)
        if res is not None:
            self.last_method = M_LK
            self.tm_streak = 0
            return res
        self.points = None
        if self.p.tm_enabled and self.tm_streak < self.p.tm_max_consecutive:
            res = self._template_match(gray, pred_box)
            if res is not None:
                self.last_method = M_TEMPLATE
                self.tm_streak += 1
                return res
        return None, 0.0

    def _track_points(self, prev_gray: Optional[np.ndarray], gray: np.ndarray, A_bg: np.ndarray,
                      prev_box: Box) -> Optional[Tuple[Box, float]]:
        p = self.p
        if prev_gray is None or self.points is None or len(self.points) < p.lk_min_points:
            return None
        lk = dict(winSize=(p.lk_win, p.lk_win), maxLevel=p.lk_levels,
                  criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        p0 = self.points
        p1, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None, **lk)
        if p1 is None:
            return None
        pb, st_b, _ = cv2.calcOpticalFlowPyrLK(gray, prev_gray, p1, None, **lk)
        fb = np.linalg.norm((pb - p0).reshape(-1, 2), axis=1)
        ok = (st.ravel() == 1) & (st_b.ravel() == 1) & (fb < p.lk_fb_thresh)
        if ok.sum() < p.lk_min_points:
            return None
        # Median-flow: ileri-geri hatası medyandan kötü olanları da at
        ok &= fb <= max(float(np.median(fb[ok])), 0.1)
        a, b = p0.reshape(-1, 2)[ok], p1.reshape(-1, 2)[ok]

        # Arka planla birlikte hareket eden noktaları ayıkla
        bg_pred = a @ A_bg[:, :2].T + A_bg[:, 2]
        resid = np.linalg.norm(b - bg_pred, axis=1)
        fg = resid > p.lk_bg_sep_thresh
        if fg.sum() >= p.lk_min_points and fg.sum() >= 0.3 * len(a) and fg.sum() < len(a):
            # Bu noktalar arasında da tutarlı çoğunluğu al (hedef tek parça hareket eder)
            a, b = a[fg], b[fg]
        if len(a) < p.lk_min_points:
            return None

        d = b - a
        med = np.median(d, axis=0)
        # Medyandan çok sapan noktalar (aykırı) atılır
        dev = np.linalg.norm(d - med, axis=1)
        keep = dev <= max(3.0 * float(np.median(dev)), 1.0)
        a, b = a[keep], b[keep]
        if len(a) < p.lk_min_points:
            return None
        med = np.median(b - a, axis=0)

        scale = 1.0
        if len(a) >= 3:
            idx = np.arange(len(a))
            if len(a) > 40:
                idx = np.random.default_rng(0).choice(len(a), 40, replace=False)
            i, j = np.triu_indices(len(idx), k=1)
            da = np.linalg.norm(a[idx[i]] - a[idx[j]], axis=1)
            db = np.linalg.norm(b[idx[i]] - b[idx[j]], axis=1)
            valid = da > 2.0
            if valid.sum() >= 3:
                scale = float(np.median(db[valid] / da[valid]))
        scale = float(np.clip(scale, 1.0 - p.lk_max_scale_step, 1.0 + p.lk_max_scale_step))

        cx, cy = box_center(prev_box)
        w, h = prev_box[2] * scale, prev_box[3] * scale
        ncx, ncy = cx + float(med[0]), cy + float(med[1])
        new_box = (ncx - w / 2.0, ncy - h / 2.0, w, h)

        # Kutunun çok dışına kaçmış noktaları bırak
        margin = 0.2 * max(w, h) + 2.0
        inside = ((b[:, 0] >= new_box[0] - margin) & (b[:, 0] <= new_box[0] + w + margin) &
                  (b[:, 1] >= new_box[1] - margin) & (b[:, 1] <= new_box[1] + h + margin))
        b = b[inside]
        self.points = b.reshape(-1, 1, 2).astype(np.float32)

        ratio = len(b) / max(self.n_seeded, 1)
        quality = float(np.clip(ratio, 0.0, 1.0) * math.exp(-float(np.median(fb[ok]))))
        return new_box, quality

    def _template_match(self, gray: np.ndarray, pred_box: Box) -> Optional[Tuple[Box, float]]:
        p = self.p
        if self.template is None:
            return None
        H, W = gray.shape[:2]
        tw, th = int(round(pred_box[2])), int(round(pred_box[3]))
        if tw < p.tm_min_size or th < p.tm_min_size:
            return None
        tmpl = self.template
        if tmpl.shape[1] != tw or tmpl.shape[0] != th:
            tmpl = cv2.resize(tmpl, (tw, th), interpolation=cv2.INTER_LINEAR)
        cx, cy = box_center(pred_box)
        sw, sh = tw * p.tm_search_scale, th * p.tm_search_scale
        x1, y1 = max(int(cx - sw / 2), 0), max(int(cy - sh / 2), 0)
        x2, y2 = min(int(cx + sw / 2), W), min(int(cy + sh / 2), H)
        if x2 - x1 <= tw or y2 - y1 <= th:
            return None
        res = cv2.matchTemplate(gray[y1:y2, x1:x2], tmpl, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(res)
        if not np.isfinite(mx) or mx < p.tm_min_score:
            return None
        return (float(x1 + loc[0]), float(y1 + loc[1]), float(tw), float(th)), float(mx) * 0.7


# ---------------------------------------------------------------------------
# 4-6) Ana takipçi
# ---------------------------------------------------------------------------

class CmcLkTracker:
    """YOLO + LK + Kalman + CMC tek hedef takipçisi.

    step() çıktısı run_on_video.py'deki çıktıyla uyumludur (state, box, score,
    predicted_center, method, frame_idx, timestamp) ve ek olarak velocity,
    camera_motion, cmc_ok, lk_points içerir.
    """

    def __init__(self, detector: Detector, params: Optional[CmcLkParams] = None) -> None:
        self.detector = detector
        self.p = params or CmcLkParams()
        self.cmc = CameraMotionEstimator(self.p)
        self.kf = KalmanBox(self.p)
        self.lk = LKTargetTracker(self.p)
        self.history: List[Tuple[int, TrackState, TrackState, str]] = []
        self.frame_idx = -1
        self._shape: Optional[Tuple[int, int]] = None
        self._prev_gray: Optional[np.ndarray] = None
        self._last_ts: Optional[float] = None
        self._prev_box: Optional[Box] = None      # önceki karedeki hedef kutusu (o karenin koordinatları)
        self._prev_dets: List[Box] = []           # önceki karedeki tüm tespitler (CMC maskesi için)
        self._last_out: Optional[dict] = None
        self.reset()

    # ----- genel -----

    def reset(self) -> None:
        """Hedefi bırakıp ARAMA'ya döner (kare geçmişi ve CMC korunur)."""
        self.state = TrackState.ARAMA
        self.kf.reset()
        self.lk.reset()
        self._cand_box: Optional[Box] = None
        self._cand_prev: Optional[Box] = None
        self._cand_conf = 0.0
        self._cand_count = 0
        self._cand_miss = 0
        self._track_frames = 0
        self._since_det = 0
        self._fail_count = 0
        self._lost_count = 0
        self._last_conf = 0.0
        self._prev_box = None
        self._lost_anchor: Optional[Box] = None   # KAYIP'a girerken hedefin görüntüdeki son yeri

    def _transition(self, new: TrackState, reason: str) -> None:
        old = self.state
        if old == new:
            return
        logger.info("kare %d: %s -> %s (%s)", self.frame_idx, old.value, new.value, reason)
        self.history.append((self.frame_idx, old, new, reason))
        self.state = new

    def _is_duplicate(self, gray: np.ndarray) -> bool:
        if self.p.dup_frame_thresh <= 0 or self._prev_gray is None or self._prev_gray.shape != gray.shape:
            return False
        a = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        b = cv2.resize(self._prev_gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        return float(cv2.absdiff(a, b).mean()) < self.p.dup_frame_thresh

    def _dt(self, ts: Optional[float]) -> float:
        nominal = 1.0 / max(self.p.fps, 1e-3)
        if ts is None or self._last_ts is None:
            dt = nominal
        else:
            dt = ts - self._last_ts
            if not (dt > 0):        # bazı video arka uçları zaman damgasını 0 döndürür
                dt = nominal
        if ts is not None:
            self._last_ts = ts
        return float(np.clip(dt, 1e-3, 1.0))

    # ----- tespit -----

    def _detect(self, frame: np.ndarray, around: Optional[Box] = None) -> List[Detection]:
        """det_low üstündeki tespitler. around verilirse o kutu çevresindeki ROI'de çalışır."""
        H, W = frame.shape[:2]
        x0 = y0 = 0
        img = frame
        if around is not None and self.p.roi_detect:
            side = max(self.p.roi_min, self.p.roi_scale * box_size(around))
            if side < 0.9 * min(W, H):
                cx, cy = box_center(around)
                x0 = int(np.clip(cx - side / 2, 0, max(W - side, 0)))
                y0 = int(np.clip(cy - side / 2, 0, max(H - side, 0)))
                img = frame[y0:y0 + int(side), x0:x0 + int(side)]
        out: List[Detection] = []
        for b, c in self.detector.detect(img) or []:
            c = float(c)
            if c < self.p.det_low:
                continue
            bx, by, bw, bh = (float(v) for v in b)
            if bw < self.p.min_box_size or bh < self.p.min_box_size:
                continue
            out.append(((bx + x0, by + y0, bw, bh), c))
        self._prev_dets.extend(d[0] for d in out)   # sonraki karenin CMC maskesi için
        return out

    def _r_yolo(self, size: float, conf: float) -> Tuple[float, float]:
        k = 1.5 - min(max(conf, 0.0), 1.0)   # güven yüksekse gürültü düşük
        return max(1.0, self.p.r_yolo_pos * size) * k, max(1.0, self.p.r_yolo_size * size) * k

    def _associate(self, dets: Sequence[Detection], extra_px: float = 0.0) -> Optional[Tuple[Detection, int, float]]:
        """ByteTrack tarzı iki aşamalı eşleştirme. ((kutu, güven), aşama, norm. d2) döndürür."""
        if not dets or not self.kf.initialized:
            return None
        pred = self.kf.box()
        size = self.kf.size()
        pa = pred[2] * pred[3]
        max_ratio = self.p.det_max_area_ratio_lost if self.state == TrackState.KAYIP else self.p.det_max_area_ratio
        best, best_cost = None, float("inf")
        for d in dets:
            if d[1] < self.p.det_high:
                continue
            ratio = (d[0][2] * d[0][3]) / max(pa, 1e-6)
            if not (1.0 / max_ratio <= ratio <= max_ratio):
                continue
            ok, nd2 = self.kf.gate(d[0], self._r_yolo(size, d[1])[0], extra_px)
            if not ok:
                continue
            cost = nd2 + (1.0 - iou(d[0], pred)) - 0.5 * d[1]
            if cost < best_cost:
                best, best_cost, best_nd2 = d, cost, nd2
        if best is not None:
            return best, 1, best_nd2
        # 2. aşama: düşük güvenli tespitler, sadece tahminle belirgin örtüşme varsa
        best_iou = self.p.low_det_iou
        for d in dets:
            if d[1] >= self.p.det_high:
                continue
            u = iou(d[0], pred)
            if u >= best_iou:
                ok, nd2 = self.kf.gate(d[0], self._r_yolo(size, d[1])[0])
                if ok:
                    best, best_iou, best_nd2 = d, u, nd2
        return (best, 2, best_nd2) if best is not None else None

    # ----- ana adım -----

    def step(self, frame_bgr: np.ndarray, timestamp: Optional[float] = None) -> dict:
        self.frame_idx += 1
        ts_out = time.time() if timestamp is None else timestamp
        H, W = frame_bgr.shape[:2]
        gray = to_gray(frame_bgr)
        if self._shape != (H, W):
            if self._shape is not None:
                logger.warning("kare boyutu değişti %s -> %s, takip sıfırlandı", self._shape, (H, W))
            self._shape = (H, W)
            self._prev_gray = None
            self._last_out = None
            self.cmc.reset()
            self.reset()
        # Tekrarlanan kare (yayın/kodlayıcı aynı kareyi yeniden verdi): yeni bilgi yok.
        # Kalman ilerletilmez; zaman damgası da işlenmez ki sonraki karenin dt'si doğru olsun.
        if self._is_duplicate(gray) and self._last_out is not None:
            out = dict(self._last_out)
            out.update(frame_idx=self.frame_idx, timestamp=ts_out, duplicate=True)
            return out
        dt = self._dt(timestamp)

        # 1) Kamera hareketi
        exclude = list(self._prev_dets)
        self._prev_dets = []
        if self._prev_box is not None:
            exclude.append(self._prev_box)
        A, cmc_ok = self.cmc.estimate(gray, exclude)

        # Önceki kare koordinatındaki her şeyi şimdiki kareye taşı
        self.kf.warp(A, cmc_ok, dt)
        if self._cand_box is not None:
            self._cand_box = warp_box(self._cand_box, A)
        if self._cand_prev is not None:
            self._cand_prev = warp_box(self._cand_prev, A)

        box: Optional[Box] = None
        score = 0.0
        method = M_YOLO
        pred_center: Optional[Point] = None

        if self.state == TrackState.ARAMA:
            box, score = self._step_search(frame_bgr, gray, dt)
        elif self.state == TrackState.ADAY:
            box, score = self._step_candidate(frame_bgr, gray, dt)
        else:
            pred = self.kf.predict(dt)
            pred_center = box_center(pred)
            if self.state == TrackState.TAKIP:
                box, score, method = self._step_track(frame_bgr, gray, A, pred)
            else:
                box, score, method = self._step_lost(frame_bgr, gray, pred)

        if box is not None:
            box = clip_box(box, W, H)
        if self.state not in (TrackState.TAKIP, TrackState.KAYIP):
            pred_center = None

        # Sonraki karenin CMC maskesi ve LK'si için
        self._prev_gray = gray
        if self.state == TrackState.TAKIP and self.kf.initialized:
            self._prev_box = self.kf.box()
        elif self.state == TrackState.KAYIP and self.kf.initialized:
            self._prev_box = self.kf.box()
        else:
            self._prev_box = self._cand_box

        vel = self.kf.velocity() if self.kf.initialized and self.state in (TrackState.TAKIP, TrackState.KAYIP) else None
        self._last_out = {
            "state": self.state.value,
            "box": box,
            "score": float(score),
            "predicted_center": pred_center,
            "method": method,
            "frame_idx": self.frame_idx,
            "timestamp": ts_out,
            "velocity": vel,                       # px/s, kamera hareketinden arındırılmış
            "camera_motion": A,                    # 2x3, önceki -> şimdiki kare
            "cmc_ok": cmc_ok,
            "cmc_info": dict(self.cmc.last_info),
            "lk_points": None if self.lk.points is None else self.lk.points.reshape(-1, 2).copy(),
            "duplicate": False,
        }
        return self._last_out

    # ----- durum işleyicileri -----

    def _step_search(self, frame: np.ndarray, gray: np.ndarray, dt: float) -> Tuple[Optional[Box], float]:
        dets = [d for d in self._detect(frame) if d[1] >= self.p.det_high]
        if not dets:
            return None, 0.0
        b, c = max(dets, key=lambda d: d[1])
        self._cand_box, self._cand_prev, self._cand_conf = b, None, c
        self._cand_count, self._cand_miss = 1, 0
        self._transition(TrackState.ADAY, f"tespit conf={c:.2f}")
        return self._maybe_confirm(gray, dt)

    def _step_candidate(self, frame: np.ndarray, gray: np.ndarray, dt: float) -> Tuple[Optional[Box], float]:
        assert self._cand_box is not None
        dets = [d for d in self._detect(frame) if d[1] >= self.p.det_high]
        limit = max(self.p.confirm_dist, 1.5 * box_size(self._cand_box))
        cx, cy = box_center(self._cand_box)
        near, near_d = None, limit
        for d in dets:
            dx, dy = box_center(d[0])
            dist = math.hypot(dx - cx, dy - cy)
            if dist <= near_d:
                near, near_d = d, dist
        if near is not None:
            self._cand_prev = self._cand_box
            self._cand_box, self._cand_conf = near
            self._cand_count += 1
            self._cand_miss = 0
            return self._maybe_confirm(gray, dt)
        self._cand_miss += 1
        if dets:
            # Tutarsız: en güvenli tespit yeni aday olur
            self._cand_box, self._cand_conf = max(dets, key=lambda d: d[1])
            self._cand_prev, self._cand_count, self._cand_miss = None, 1, 0
            return self._cand_box, self._cand_conf
        if self._cand_miss > self.p.confirm_max_miss:
            self._transition(TrackState.ARAMA, "aday doğrulanamadı: tespit yok")
            self.reset()
            return None, 0.0
        return None, 0.0

    def _maybe_confirm(self, gray: np.ndarray, dt: float) -> Tuple[Optional[Box], float]:
        assert self._cand_box is not None
        if self._cand_count < self.p.confirm_frames:
            return self._cand_box, self._cand_conf
        box, conf = self._cand_box, self._cand_conf
        # Hız sıfırdan başlar (büyük belirsizlikle); iki tespitten türetilen hız
        # CMC hatası ve kutu titremesi yüzünden güvenilmez, Kalman birkaç karede öğrenir.
        self.kf.init(box)
        self.lk.init(gray, box)
        self._track_frames = self._since_det = self._fail_count = self._lost_count = 0
        self._last_conf = conf
        self._cand_box = self._cand_prev = None
        self._transition(TrackState.TAKIP, f"{self._cand_count} kare tutarlı tespit")
        return box, conf

    def _step_track(self, frame: np.ndarray, gray: np.ndarray, A: np.ndarray,
                    pred: Box) -> Tuple[Optional[Box], float, str]:
        p = self.p
        H, W = gray.shape[:2]
        self._track_frames += 1
        self._since_det += 1
        size = self.kf.size()

        # --- LK ölçümü ---
        prev_box = self._prev_box if self._prev_box is not None else pred
        lk_box, lk_q = self.lk.track(self._prev_gray, gray, A, pred, prev_box)
        lk_ok = lk_box is not None
        if lk_ok:
            if self.lk.last_method == M_TEMPLATE:
                pos_std, size_std = max(1.5, p.r_tm_pos * size), 1e3   # şablon boyut ölçmez
            else:
                pos_std = max(1.0, p.r_lk_pos * size) * (2.0 - lk_q)
                size_std = max(2.0, p.r_lk_size * size)
            if self.kf.gate(lk_box, pos_std)[0]:
                self.kf.update(lk_box, pos_std, size_std)
            else:
                logger.debug("kare %d: LK ölçümü kapı dışında, atıldı", self.frame_idx)
                lk_ok, lk_box = False, None
                self.lk.points = None

        # --- YOLO ---
        need_det = (p.detect_every <= 1 or self._track_frames % p.detect_every == 0
                    or not lk_ok or lk_q < p.lk_min_quality
                    or self._since_det >= p.max_frames_without_det // 2)
        match = None
        if need_det:
            drift = p.gate_drift_rel * size * self._since_det
            dets = self._detect(frame, around=self.kf.box())
            match = self._associate(dets, drift)
            if match is None and not lk_ok and p.roi_detect:
                match = self._associate(self._detect(frame), drift)   # ROI'de yoksa tüm karede bak
        if match is not None:
            (dbox, dconf), stage, nd2 = match
            ps, ss = self._r_yolo(size, dconf)
            if nd2 > 1.0:
                # İstatistiksel kapının dışında ama piksel/kayma toleransı içinde:
                # LK kaymış demektir; hız bozulmasın diye yeniden konumlandır.
                self.kf.relocate(dbox)
            else:
                self.kf.update(dbox, ps, ss)
            self.lk.init(gray, dbox, refresh_template=(stage == 1))
            self._since_det = 0
            self._last_conf = dconf if stage == 1 else max(self._last_conf * 0.9, dconf)
            method = M_LK_YOLO if lk_ok else M_YOLO
            raw = dbox
        elif lk_ok:
            method = self.lk.last_method
            raw = lk_box
            # Noktalar azaldıysa veya vakti geldiyse Kalman kutusunda yeniden ekle
            n = 0 if self.lk.points is None else len(self.lk.points)
            if n < max(p.lk_min_points * 2, 0.5 * self.lk.n_seeded) or self.lk.frames_since_seed >= p.lk_reseed_every:
                self.lk.init(gray, self.kf.box(), refresh_template=False)
        else:
            method = M_KALMAN
            raw = None
            self.kf.damp_velocity(p.kf_coast_vel_decay, p.kf_coast_size_vel_decay)

        self._fail_count = 0 if (lk_ok or match is not None) else self._fail_count + 1

        # --- Durum geçişleri ---
        kb = self.kf.box()
        kcx, kcy = box_center(kb)
        margin = 0.5 * box_size(kb)
        reason = None
        if self._fail_count >= p.track_fail_patience:
            reason = f"{self._fail_count} kare LK ve YOLO başarısız"
        elif self._since_det >= p.max_frames_without_det:
            reason = f"{self._since_det} karedir YOLO doğrulamadı"
        elif self._fail_count > 0 and not (-margin <= kcx <= W + margin and -margin <= kcy <= H + margin):
            reason = "hedef kadraj dışına çıktı"
        if reason is not None:
            self._lost_count = 0
            self._lost_anchor = self._prev_box if self._prev_box is not None else kb
            self.lk.reset()
            self._transition(TrackState.KAYIP, reason)
            return None, 0.0, M_KALMAN

        decay = math.exp(-self._since_det / max(p.max_frames_without_det, 1))
        if match is not None:
            score = self._last_conf
        elif lk_ok:
            score = self._last_conf * decay * (0.5 + 0.5 * lk_q)
        else:
            score = self._last_conf * decay * 0.3
        out = kb if (p.output_smoothed or raw is None) else raw
        return out, score, method

    def _near_anchor(self, dets: Sequence[Detection], extra: float) -> Optional[Tuple[Detection, int, float]]:
        """İkinci hipotez: kamera hedefi kovalıyorsa hedef görüntüde son görüldüğü yerin
        yakınında kalır (CMC ile taşınan Kalman tahmini ise arka planla birlikte kayar)."""
        if self._lost_anchor is None:
            return None
        a = self._lost_anchor
        size = box_size(a)
        radius = max(self.p.gate_min_px, self.p.gate_size_rel * size) + extra
        ax, ay = box_center(a)
        best, best_d = None, radius
        for d in dets:
            if d[1] < self.p.det_high:
                continue
            ratio = (d[0][2] * d[0][3]) / max(a[2] * a[3], 1e-6)
            if not (1.0 / self.p.det_max_area_ratio_lost <= ratio <= self.p.det_max_area_ratio_lost):
                continue
            dx, dy = box_center(d[0])
            dist = math.hypot(dx - ax, dy - ay)
            if dist <= best_d:
                best, best_d = d, dist
        return (best, 1, 0.0) if best is not None else None

    def _step_lost(self, frame: np.ndarray, gray: np.ndarray, pred: Box) -> Tuple[Optional[Box], float, str]:
        self._lost_count += 1
        self.kf.damp_velocity(self.p.kf_coast_vel_decay, self.p.kf_coast_size_vel_decay)
        extra = self.p.lost_search_rel * self.kf.size() * self._lost_count
        dets = self._detect(frame)
        match = self._associate(dets, extra)
        if match is None:
            match = self._near_anchor(dets, extra)
        if match is not None and match[1] == 1:
            (dbox, dconf), _, _ = match
            self.kf.relocate(dbox)
            self.lk.init(gray, dbox)
            self._track_frames = self._since_det = self._fail_count = 0
            self._last_conf = dconf
            self._transition(TrackState.TAKIP, f"KAYIP'ta {self._lost_count}. karede yeniden bulundu")
            box = self.kf.box() if self.p.output_smoothed else dbox
            return box, dconf, M_YOLO
        if self._lost_count >= self.p.lost_max_frames:
            self._transition(TrackState.ARAMA, f"{self._lost_count} kare boyunca bulunamadı")
            self.reset()
        return None, 0.0, M_KALMAN


# ---------------------------------------------------------------------------
# Çizim ve video demosu
# ---------------------------------------------------------------------------

BOX_COLOR_BGR = (0, 0, 255)
STATE_COLORS = {"ARAMA": (200, 200, 200), "ADAY": (0, 255, 255), "TAKIP": (0, 255, 0), "KAYIP": (0, 165, 255)}
METHOD_COLORS = {M_YOLO: (255, 120, 0), M_LK: (0, 255, 0), M_LK_YOLO: (255, 255, 0),
                 M_TEMPLATE: (180, 105, 255), M_KALMAN: (0, 165, 255)}


def _put(frame: np.ndarray, text: str, y: int, color: Tuple[int, int, int]) -> None:
    cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)


def draw(frame: np.ndarray, out: dict, debug: bool = False) -> None:
    if out["box"] is not None:
        x, y, w, h = (int(round(v)) for v in out["box"])
        cv2.rectangle(frame, (x, y), (x + w, y + h), BOX_COLOR_BGR, 2)
    if out["predicted_center"] is not None:
        cx, cy = (int(round(v)) for v in out["predicted_center"])
        cv2.drawMarker(frame, (cx, cy), (255, 255, 0), cv2.MARKER_CROSS, 10, 1)
        if out.get("velocity") is not None:
            vx, vy = out["velocity"]
            cv2.arrowedLine(frame, (cx, cy), (int(cx + vx * 0.25), int(cy + vy * 0.25)),
                            (255, 255, 0), 1, cv2.LINE_AA, tipLength=0.3)
    if debug and out.get("lk_points") is not None:
        for px, py in out["lk_points"]:
            cv2.circle(frame, (int(px), int(py)), 1, (0, 255, 0), -1)
    _put(frame, f"#{out['frame_idx']} {out['state']} skor={out['score']:.2f}", 25,
         STATE_COLORS.get(out["state"], (255, 255, 255)))
    _put(frame, f"yontem: {out['method']}", 50, METHOD_COLORS.get(out["method"], (255, 255, 255)))
    if debug:
        A = out["camera_motion"]
        info = out.get("cmc_info", {})
        _put(frame, f"CMC {info.get('method', '-')} dx={A[0, 2]:+.1f} dy={A[1, 2]:+.1f} "
                    f"n={info.get('inliers', 0)}", 75, (255, 255, 255) if out["cmc_ok"] else (0, 0, 255))


def process_video(video: str, tracker: CmcLkTracker, csv_path: str, out_video: Optional[str] = None,
                  show: bool = False, max_frames: Optional[int] = None, debug: bool = False) -> int:
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f"Video açılamadı: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or -1
    writer = None
    n = 0
    t0 = time.time()
    with open(csv_path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "time_s", "state", "x", "y", "w", "h", "score", "method", "vx", "vy", "cam_dx", "cam_dy"])
        while max_frames is None or n < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            ts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            out = tracker.step(frame, timestamp=ts)
            box = out["box"] or ("", "", "", "")
            vel = out["velocity"] or ("", "")
            A = out["camera_motion"]
            fmt = lambda v: f"{v:.1f}" if v != "" else ""  # noqa: E731
            wr.writerow([out["frame_idx"], f"{ts:.3f}", out["state"], *[fmt(v) for v in box],
                         f"{out['score']:.4f}", out["method"], *[fmt(v) for v in vel],
                         f"{A[0, 2]:.2f}", f"{A[1, 2]:.2f}"])
            draw(frame, out, debug)
            if out_video:
                if writer is None:
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                writer.write(frame)
            if show:
                cv2.imshow("CMC + LK + Kalman", frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
            n += 1
            if n % 100 == 0:
                el = time.time() - t0
                print(f"  {n}/{total if total > 0 else '?'} kare, {n / el:.1f} fps, "
                      f"durum={out['state']}, yontem={out['method']}", flush=True)
    cap.release()
    if writer is not None:
        writer.release()
    if show:
        cv2.destroyAllWindows()
    el = time.time() - t0
    print(f"{n} kare {el:.1f} sn'de işlendi ({n / max(el, 1e-6):.1f} fps)")
    return n


def main() -> None:
    # YOLO sarmalayıcısı ve yardımcılar run_on_video.py ile ortak
    from run_on_video import UltralyticsDetector, auto_yolo_device, default_weights, has_display, to_h264

    ap = argparse.ArgumentParser(description="CMC + YOLO + Lucas-Kanade + Kalman takip demosu")
    ap.add_argument("--video", required=True)
    ap.add_argument("--weights", default=None, help="YOLO .pt. Boşsa hibrit_takip/modeller içindeki model")
    ap.add_argument("--classes", type=int, nargs="*", default=None)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None, help="'0', 'mps' veya 'cpu'. Boşsa otomatik")
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--csv", default="sonuc_lk.csv")
    ap.add_argument("--out-video", default=None)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--debug-draw", action="store_true", help="LK noktalarını ve CMC bilgisini çiz")
    ap.add_argument("--log-level", default="INFO")
    defaults = CmcLkParams()
    for fld in dataclasses.fields(CmcLkParams):
        flag = f"--{fld.name.replace('_', '-')}"
        val = getattr(defaults, fld.name)
        if isinstance(val, bool):
            ap.add_argument(flag, action=argparse.BooleanOptionalAction, default=None)
        elif fld.name == "cmc_model":
            ap.add_argument(flag, choices=["similarity", "affine"], default=None)
        else:
            ap.add_argument(flag, type=type(val), default=None)
    args = ap.parse_args()
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(name)s %(levelname)s: %(message)s")

    overrides = {f.name: getattr(args, f.name) for f in dataclasses.fields(CmcLkParams)
                 if getattr(args, f.name) is not None}
    if "fps" not in overrides:
        cap = cv2.VideoCapture(args.video)
        vfps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        if vfps and vfps > 0:
            overrides["fps"] = float(vfps)
    params = dataclasses.replace(defaults, **overrides)

    show = args.show and has_display()
    weights = args.weights
    if weights and not os.path.isfile(weights) and not os.path.basename(weights).lower().startswith(("yolo", "rtdetr")):
        print(f"Uyarı: '{weights}' bulunamadı; modeller/ klasöründeki model kullanılacak.")
        weights = None
    weights = weights or default_weights()
    device = args.device or auto_yolo_device()
    half = args.half and device != "cpu"
    print(f"YOLO modeli: {weights}  cihaz={device} ({'FP16' if half else 'FP32'})")
    detector = UltralyticsDetector(weights, imgsz=args.imgsz, classes=args.classes, device=device, half=half)
    tracker = CmcLkTracker(detector, params)
    process_video(args.video, tracker, args.csv, args.out_video, show=show,
                  max_frames=args.max_frames, debug=args.debug_draw)
    print(f"CSV: {args.csv}")
    if args.out_video:
        print(f"Video: {to_h264(args.out_video) or args.out_video}")


if __name__ == "__main__":
    main()
