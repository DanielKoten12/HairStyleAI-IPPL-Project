# backend/salonai/models/face_shape_onnx.py
from __future__ import annotations
from pathlib import Path
from typing import Dict, Tuple, Optional
import json
import numpy as np
import cv2
import onnxruntime as ort

class FaceShapeONNX:
    """
    Klasifikasi bentuk wajah dari gambar RGB (NCHW 224x224).
    Akan dipakai pada crop wajah (dari landmark).
    """
    def __init__(self, sess: ort.InferenceSession, labels: Dict[int, str], img_size: int = 224):
        self.sess = sess
        self.labels = labels
        self.img_size = img_size
        self.in_name = self.sess.get_inputs()[0].name
        self.out_name = self.sess.get_outputs()[0].name

    # ---------- utils ----------
    @staticmethod
    def _preprocess_rgb(rgb: np.ndarray, size: int = 224) -> np.ndarray:
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        # guard: kalau gambar raksasa, kecilkan dulu biar cepat
        h, w = rgb.shape[:2]
        if max(h, w) > 1500:
            s = 1500 / max(h, w)
            rgb = cv2.resize(rgb, (int(w*s), int(h*s)), interpolation=cv2.INTER_AREA)
        # resize ke input model
        rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
        x = rgb.astype(np.float32) / 255.0
        x = (x - 0.5) / 0.5              # normalisasi sederhana
        x = np.transpose(x, (2, 0, 1))[None, ...]  # NCHW + batch
        return x

    @staticmethod
    def _softmax(z: np.ndarray) -> np.ndarray:
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def _top1(self, probs: np.ndarray) -> Tuple[str, float, Dict[str, float]]:
        p = probs[0]
        idx = int(np.argmax(p))
        name = self.labels.get(idx, str(idx))
        conf = float(p[idx])
        dist = {self.labels.get(i, str(i)): float(p[i]) for i in range(len(p))}
        return name, conf, dist

    # ---------- inference ----------
    def predict(self, rgb: np.ndarray) -> Tuple[str, float, Dict[str, float]]:
        x = self._preprocess_rgb(rgb, self.img_size)
        logits = self.sess.run([self.out_name], {self.in_name: x})[0]
        probs = self._softmax(logits)
        return self._top1(probs)

    # ---------- loader ----------
    @classmethod
    def load(cls, img_size: int = 224) -> "FaceShapeONNX":
        """
        Cari file di:
          A) backend/models/
          B) backend/salonai/models/
        Nama yang dicari:
          - face_shape_resnet18.onnx  (atau face_shape.onnx)
          - face_shape_labels.json
        """
        here = Path(__file__).resolve()
        candidates = [
            here.parents[2] / "models",   # backend/models
            here.parent,                  # backend/salonai/models
        ]

        def find_one(names) -> Optional[Path]:
            for base in candidates:
                for n in names:
                    p = base / n
                    if p.exists():
                        return p
            return None

        onnx_path = find_one(["face_shape_resnet18.onnx", "face_shape.onnx"])
        lbl_path  = find_one(["face_shape_labels.json"])

        if not (onnx_path and lbl_path):
            raise FileNotFoundError(
                "File face-shape ONNX tidak lengkap. "
                "Butuh: face_shape(_resnet18).onnx dan face_shape_labels.json "
                "di backend/models/ atau salonai/models/."
            )

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        with open(lbl_path, "r", encoding="utf-8") as f:
            labels = {int(k): v for k, v in json.load(f).items()}

        return cls(sess, labels, img_size=img_size)
