# backend/salonai/analyzer/face.py
from __future__ import annotations
from typing import List, Tuple, Dict
import math
import numpy as np

# --- Mediapipe FaceMesh (lazy init biar aman di Windows / reload) ---
try:
    import mediapipe as mp  # type: ignore
except Exception as e:  # kasih pesan jelas kalau belum terpasang
    raise RuntimeError(
        "Mediapipe belum terpasang di environment ini. "
        "Jalankan: pip install mediapipe==0.10.14"
    ) from e

# -------------------------------------------------
# INDEX LANDMARK MediaPipe FaceMesh (468 titik)
# -------------------------------------------------
LM = {
    "top_head": 10,        # atas dahi
    "chin": 152,           # dagu
    "temple_left": 234,    # pelipis/pipi kiri
    "temple_right": 454,   # pelipis/pipi kanan
    "cheek_left": 234,     # pipi kiri (pakai sama)
    "cheek_right": 454,    # pipi kanan (pakai sama)
    "jaw_left": 234,       # rahang kiri (aproksimasi)
    "jaw_right": 454,      # rahang kanan (aproksimasi)
}

# -------------------------------------------------
# Util kecil
# -------------------------------------------------
Point = Tuple[int, int]
Box   = Tuple[int, int, int, int]

def _dist(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])

def _clamp_rect(rect: Box, w_img: int, h_img: int) -> Box:
    x, y, w, h = rect
    x = max(0, min(x, max(0, w_img - 1)))
    y = max(0, min(y, max(0, h_img - 1)))
    w = max(0, min(w, w_img - x))
    h = max(0, min(h, h_img - y))
    return (int(x), int(y), int(w), int(h))

# -------------------------------------------------
# Lazy singleton untuk FaceMesh
# -------------------------------------------------
_mp_face_mesh = None

def _get_facemesh():
    global _mp_face_mesh
    if _mp_face_mesh is None:
        # static_image_mode=True → cocok untuk foto tunggal
        _mp_face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.5,
        )
    return _mp_face_mesh

# -------------------------------------------------
# 1) Deteksi landmark wajah → list[(x,y)] panjang 468
#    Input harus RGB uint8 (kontigu)
# -------------------------------------------------
def detect_landmarks(rgb: np.ndarray) -> List[Point]:
    h, w = rgb.shape[:2]

    # Pastikan dtype & contiguous (jaga2)
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    rgb = np.ascontiguousarray(rgb)

    facemesh = _get_facemesh()
    results = facemesh.process(rgb)

    if not results.multi_face_landmarks:
        return []

    face_lm = results.multi_face_landmarks[0]
    pts: List[Point] = []
    for lm in face_lm.landmark:
        x = int(lm.x * w)
        y = int(lm.y * h)
        pts.append((x, y))
    return pts

# -------------------------------------------------
# 2) Hitung rasio wajah untuk klasifikasi bentuk
# -------------------------------------------------
def ratios_from_pts(pts: List[Point], rgb: np.ndarray) -> Dict[str, float]:
    h, w = rgb.shape[:2]

    top     = pts[LM["top_head"]]
    chin    = pts[LM["chin"]]
    cheek_l = pts[LM["cheek_left"]]
    cheek_r = pts[LM["cheek_right"]]
    jaw_l   = pts[LM["jaw_left"]]
    jaw_r   = pts[LM["jaw_right"]]

    face_width  = _dist(cheek_l, cheek_r)
    face_height = _dist(top, chin)
    jaw_width   = _dist(jaw_l, jaw_r)

    # hindari div-0
    face_height = face_height if face_height != 0 else 1.0
    face_width  = face_width  if face_width  != 0 else 1.0

    ratio_wh       = face_width / face_height      # lebar/tinggi
    ratio_jaw      = jaw_width / face_width        # rahang/lebar
    ratio_longness = face_height / face_width      # tinggi/lebar

    return {
        "face_width": float(face_width),
        "face_height": float(face_height),
        "jaw_width": float(jaw_width),
        "ratio_wh": float(ratio_wh),
        "ratio_jaw": float(ratio_jaw),
        "ratio_longness": float(ratio_longness),
    }

# -------------------------------------------------
# 3) Klasifikasi bentuk wajah (heuristik sederhana)
#    Kategori: round, square, oval, heart, long
# -------------------------------------------------
def classify_face_shape(r: Dict[str, float]) -> str:
    ratio_wh  = r["ratio_wh"]
    ratio_jaw = r["ratio_jaw"]
    ratio_long = r["ratio_longness"]

    # panjang / lonjong
    if ratio_long > 1.4:
        return "long"

    # bulat → lebar ~ tinggi, rahang tidak lebar
    if 0.9 <= ratio_wh <= 1.1 and ratio_jaw < 0.9:
        return "round"

    # kotak → lebar ~ tinggi, rahang lebar
    if 0.9 <= ratio_wh <= 1.1 and ratio_jaw >= 0.9:
        return "square"

    # heart → dahi/pipi lebar, rahang mengecil
    if ratio_wh > 1.05 and ratio_jaw < 0.8:
        return "heart"

    # fallback
    return "oval"

# -------------------------------------------------
# 4) ROI rambut (lebih lebar agar afro/coily ikut terbaca)
# -------------------------------------------------
def hair_roi_from_pts(pts: List[Point], rgb: np.ndarray) -> Box:
    """
    Ambil area rambut yang lebar (kiri-kanan) dan cukup tinggi.
    Hasil diklamp agar selalu di dalam gambar.
    """
    h, w = rgb.shape[:2]

    tl   = pts[LM["temple_left"]]
    tr   = pts[LM["temple_right"]]
    top  = pts[LM["top_head"]]

    # vertikal: dari sedikit di atas dahi sampai ± bawah telinga/pipi
    y1 = max(0, top[1] - int(0.30 * h))
    y2 = min(h, max(tl[1], tr[1]) + int(0.25 * h))

    # horizontal: lebarkan di luar pelipis
    base_left  = min(tl[0], tr[0])
    base_right = max(tl[0], tr[0])
    x1 = max(0, base_left  - int(0.25 * w))
    x2 = min(w, base_right + int(0.25 * w))

    rect = (int(x1), int(y1), int(max(1, x2 - x1)), int(max(1, y2 - y1)))
    return _clamp_rect(rect, w, h)
