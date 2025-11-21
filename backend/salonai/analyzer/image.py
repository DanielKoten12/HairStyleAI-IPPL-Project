# backend/salonai/analyzer/image.py
import os
import uuid
from typing import List, Tuple, Optional
import cv2
import numpy as np

# Folder untuk nyimpen upload foto user dan hasil overlay
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEDIA_DIR = os.path.join(BASE_DIR, "media")
os.makedirs(MEDIA_DIR, exist_ok=True)

# -----------------------------
# File I/O helpers
# -----------------------------
def _safe_ext(filename: str) -> str:
    """
    Ijinkan hanya jpg/jpeg/png. Selain itu -> .jpg
    """
    lower = (filename or "").lower()
    if lower.endswith(".jpg") or lower.endswith(".jpeg"):
        return ".jpg"
    if lower.endswith(".png"):
        return ".png"
    return ".jpg"


def path_to_filename(path: str) -> str:
    """C:/.../media/abc123.jpg -> abc123.jpg"""
    return os.path.basename(path)


def save_upload(file) -> str:
    """
    Simpan UploadFile FastAPI ke folder media/.
    Return: full path file yang disimpan.
    """
    ext = _safe_ext(getattr(file, "filename", ""))
    new_name = f"{uuid.uuid4().hex}{ext}"
    out_path = os.path.join(MEDIA_DIR, new_name)

    with open(out_path, "wb") as f:
        f.write(file.file.read())

    return out_path


def imread_bgr(path: str) -> Optional[np.ndarray]:
    """
    Baca gambar dari disk menjadi ndarray OpenCV BGR.
    Return None kalau gagal.
    """
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    # Kalau PNG RGBA, buang alpha -> BGR
    if len(img.shape) == 3 and img.shape[2] == 4:
        # BGRA -> BGR
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img

# -----------------------------
# Image format / resize helpers
# -----------------------------
def ensure_rgb_uint8(bgr: np.ndarray) -> np.ndarray:
    """
    Pastikan gambar dalam format RGB uint8 kontigu
    (cocok untuk mediapipe/onnx runtime).
    - Mengatasi input dengan alpha channel.
    """
    if bgr is None:
        raise ValueError("ensure_rgb_uint8 got None")

    # Jika ada alpha (BGRA), buang
    if len(bgr.shape) == 3 and bgr.shape[2] == 4:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_BGRA2BGR)

    # BGR -> RGB
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # uint8 & contiguous
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    rgb = np.ascontiguousarray(rgb)
    return rgb


def downscale_if_needed(img: np.ndarray, max_side: int = 1024) -> np.ndarray:
    """
    Perkecil gambar jika sisi terpanjang > max_side (default 1024).
    Menjaga rasio aspek. Percepat landmark & klasifikasi.
    """
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return img
    scale = max_side / float(longest)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized


def to_square_resize(img: np.ndarray, size: int = 224) -> np.ndarray:
    """
    Utility opsional: center-pad ke kotak lalu resize ke (size x size).
    Cocok bila nanti butuh normalisasi sebelum ONNX.
    """
    h, w = img.shape[:2]
    side = max(h, w)
    # buat kanvas RGB putih
    canvas = np.full((side, side, 3), 255, dtype=np.uint8)
    y0 = (side - h) // 2
    x0 = (side - w) // 2
    canvas[y0:y0 + h, x0:x0 + w] = img
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)

# -----------------------------
# Geometry helpers (ROI/rect)
# -----------------------------
Point = Tuple[int, int]
Box = Tuple[int, int, int, int]

def rect_from_landmarks(pts: List[Point]) -> Box:
    """
    Ambil bounding box wajah dari list landmark (x,y).
    Return (x, y, w, h) sebagai int.
    """
    xs = [int(p[0]) for p in pts]
    ys = [int(p[1]) for p in pts]
    x1, y1 = min(xs), min(ys)
    x2, y2 = max(xs), max(ys)
    return (x1, y1, x2 - x1, y2 - y1)


def clamp_rect(rect: Box, w_img: int, h_img: int) -> Box:
    """
    Clamp rect agar tetap di dalam batas gambar.
    """
    x, y, w, h = rect
    x = max(0, min(x, w_img - 1))
    y = max(0, min(y, h_img - 1))
    w = max(0, min(w, w_img - x))
    h = max(0, min(h, h_img - y))
    return (x, y, w, h)


def crop_rect_safe(img: np.ndarray, rect: Box) -> np.ndarray:
    """
    Crop aman. Jika rect di luar, akan di-clamp dulu.
    """
    h, w = img.shape[:2]
    x, y, ww, hh = clamp_rect(rect, w, h)
    if ww <= 0 or hh <= 0:
        return img
    return img[y:y + hh, x:x + ww]
