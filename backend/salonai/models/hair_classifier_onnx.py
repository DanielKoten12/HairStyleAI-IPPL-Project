from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import cv2
import onnxruntime as ort

# Lokasi file ONNX (default)
ROOT = Path(__file__).resolve().parents[2]  # .../backend
DEFAULT_MODEL_DIR = ROOT / "models"

LEN_MODEL_PATH  = Path(
    # bisa override via env var kalau perlu
    Path.cwd().joinpath("models", "hair_length.onnx")
    if not (DEFAULT_MODEL_DIR / "hair_length.onnx").exists()
    else DEFAULT_MODEL_DIR / "hair_length.onnx"
)
TYPE_MODEL_PATH = Path(
    Path.cwd().joinpath("models", "hair_type.onnx")
    if not (DEFAULT_MODEL_DIR / "hair_type.onnx").exists()
    else DEFAULT_MODEL_DIR / "hair_type.onnx"
)

# Label yang kamu pakai
HAIR_LENGTH_LABELS = ["extra_pendek", "pendek", "sedang", "panjang"]
HAIR_TYPE_LABELS = [
    "lurus",
    "wavy_tipis", "wavy_sedang", "wavy_tebal",
    "curl_longgar", "curl_sedang", "curl_rapat",
    "coiled",
]

def _softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)

def _preprocess(rgb: np.ndarray, size: int = 224) -> np.ndarray:
    # input: RGB uint8 HxWx3
    img = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    img = img.astype(np.float32) / 255.0
    # CHW
    img = np.transpose(img, (2, 0, 1))
    # (1,C,H,W)
    return img[None, ...]

@dataclass
class HairClassifierONNX:
    ort_len: ort.InferenceSession | None
    ort_type: ort.InferenceSession | None
    len_in: str | None
    type_in: str | None
    len_out: str | None
    type_out: str | None

    @classmethod
    def load(cls,
             len_path: Path = LEN_MODEL_PATH,
             type_path: Path = TYPE_MODEL_PATH) -> "HairClassifierONNX":
        # Buat session kalau file ada, kalau tidak -> None (graceful)
        def make_session(p: Path):
            if p is None or not p.exists():
                return None
            providers = ["CPUExecutionProvider"]
            return ort.InferenceSession(str(p), providers=providers)

        ort_len  = make_session(len_path)
        ort_type = make_session(type_path)

        def io_names(sess: ort.InferenceSession) -> Tuple[str, str]:
            inp = sess.get_inputs()[0].name
            out = sess.get_outputs()[0].name
            return inp, out

        len_in, len_out = (io_names(ort_len) if ort_len else (None, None))
        type_in, type_out = (io_names(ort_type) if ort_type else (None, None))

        return cls(ort_len, ort_type, len_in, type_in, len_out, type_out)

    def predict(self, rgb: np.ndarray) -> Tuple[str, Dict[str, float], str, Dict[str, float]]:
        """
        Mengembalikan:
          (pred_length, dict_length_probs, pred_type, dict_type_probs)
        """
        x = _preprocess(rgb)  # (1,C,H,W) float32

        # --- Hair Length ---
        pred_len = "unknown"
        len_scores: Dict[str, float] = {}
        if self.ort_len:
            out = self.ort_len.run([self.len_out], {self.len_in: x})[0]  # (1, num_cls)
            prob = _softmax(out)[0]
            idx = int(prob.argmax())
            pred_len = HAIR_LENGTH_LABELS[idx]
            len_scores = {HAIR_LENGTH_LABELS[i]: float(prob[i]) for i in range(len(prob))}

        # --- Hair Type ---
        pred_type = "unknown"
        type_scores: Dict[str, float] = {}
        if self.ort_type:
            out = self.ort_type.run([self.type_out], {self.type_in: x})[0]  # (1, num_cls)
            prob = _softmax(out)[0]
            idx = int(prob.argmax())
            pred_type = HAIR_TYPE_LABELS[idx]
            type_scores = {HAIR_TYPE_LABELS[i]: float(prob[i]) for i in range(len(prob))}

        return pred_len, len_scores, pred_type, type_scores
