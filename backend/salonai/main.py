# backend/salonai/main.py
from salonai.models.hair_classifier_onnx import HairClassifierONNX
from salonai.models.face_shape_onnx import FaceShapeONNX
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import time
import os
import cv2
import numpy as np

from salonai.schemas import (
    AnalyzeResult, SuggestRequest, SuggestResponse, StyleSuggestion,
)
from salonai.analyzer.image import (
    save_upload, imread_bgr, ensure_rgb_uint8, rect_from_landmarks,
    MEDIA_DIR, path_to_filename
)
from salonai.analyzer.face import (
    detect_landmarks, ratios_from_pts, classify_face_shape, hair_roi_from_pts
)
from salonai.recommendation import suggest_styles

app = FastAPI(title="Salon AI — Analyzer")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/media", StaticFiles(directory=MEDIA_DIR), name="media")

# ===== Model globals =====
HAIR_CLS: HairClassifierONNX | None = None
FACE_CLS: FaceShapeONNX | None = None

@app.on_event("startup")
def _load_models():
    global HAIR_CLS, FACE_CLS
    # hair (length + type)
    try:
        HAIR_CLS = HairClassifierONNX.load()
        print("✓ HairClassifierONNX loaded.")
    except Exception as e:
        print(f"⚠️  HairClassifierONNX not loaded: {type(e).__name__}: {e}")

    # face shape
    try:
        FACE_CLS = FaceShapeONNX.load()
        print("✓ FaceShapeONNX loaded.")
    except Exception as e:
        print(f"⚠️  FaceShapeONNX not loaded (fallback ke rule-based): {type(e).__name__}: {e}")

@app.get("/health")
def health():
    return {"status": "ok"}

def _expand_box(x1, y1, x2, y2, w, h, margin=0.15):
    """Perbesar bbox dengan margin proporsional & clamp ke frame."""
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    bw = (x2 - x1) * (1.0 + margin * 2)
    bh = (y2 - y1) * (1.0 + margin * 2)
    nx1 = int(max(0, cx - bw / 2))
    ny1 = int(max(0, cy - bh / 2))
    nx2 = int(min(w, cx + bw / 2))
    ny2 = int(min(h, cy + bh / 2))
    return nx1, ny1, nx2, ny2

@app.post("/analyze", response_model=AnalyzeResult)
async def analyze(file: UploadFile = File(...)):
    """
    Alur:
      - simpan → RGB
      - landmark
      - face-shape: pakai FaceShapeONNX kalau ada, jika tidak fallback rule-based
      - ROI rambut → prediksi hair_type (crop) & hair_length (full)
    """
    t0 = time.time()
    try:
        # simpan & baca
        path = save_upload(file)
        bgr = imread_bgr(path)
        if bgr is None:
            raise HTTPException(400, "Invalid image (use JPG/PNG)")
        rgb = ensure_rgb_uint8(bgr)

        # landmark
        pts = detect_landmarks(rgb)
        if not pts:
            raise HTTPException(422, "No face detected")

        # face-shape via ONNX (crop wajah), fallback ke rule
        H, W = rgb.shape[:2]
        # bbox wajah dari landmark
        x, y, w, h = rect_from_landmarks(pts)
        x1, y1, x2, y2 = x, y, x + w, y + h
        # sedikit diperbesar agar ada konteks dahi & pipi
        x1, y1, x2, y2 = _expand_box(x1, y1, x2, y2, W, H, margin=0.10)
        face_crop = rgb[y1:y2, x1:x2].copy() if (x2 > x1 and y2 > y1) else rgb

        if FACE_CLS is not None:
            pred_face, face_conf, face_dist = FACE_CLS.predict(face_crop)
            face_shape = pred_face
            # bisa ditaruh ke debug kalau perlu: face_conf, face_dist
            ratios = ratios_from_pts(pts, rgb)  # tetap hitung untuk debug
        else:
            ratios = ratios_from_pts(pts, rgb)
            face_shape = classify_face_shape(ratios)

        # ROI rambut
        rx, ry, rw, rh = hair_roi_from_pts(pts, rgb)
        rx2, ry2 = rx + rw, ry + rh
        rx = max(0, rx); ry = max(0, ry)
        hair_crop = rgb[ry:ry2, rx:rx2] if (rw > 0 and rh > 0) else rgb

        # hair models (length & type)
        hair_type = "-"
        hair_length = "-"
        hair_type_conf = None
        hair_length_conf = None
        hair_score_map = {}
        len_score_map = {}

        if HAIR_CLS is not None:
            # type dari crop rambut
            pred_len_a, len_scores_a, pred_type_a, type_scores_a = HAIR_CLS.predict(hair_crop)
            hair_type = pred_type_a or "-"
            hair_score_map = type_scores_a or {}
            if hair_score_map:
                hair_type_conf = float(max(hair_score_map.values()))

            # length dari frame penuh
            pred_len_b, len_scores_b, _, _ = HAIR_CLS.predict(rgb)
            hair_length = pred_len_b or "-"
            len_score_map = len_scores_b or {}
            if len_score_map:
                hair_length_conf = float(max(len_score_map.values()))

        # hasil & debug
        filename = path_to_filename(path)
        box = rect_from_landmarks(pts)

        debug = {**ratios}
        for k, v in hair_score_map.items():
            debug[f"hairtype_{k}"] = float(v)
        for k, v in len_score_map.items():
            debug[f"hairlen_{k}"] = float(v)

        t_elapsed = time.time() - t0
        debug["latency_sec"] = float(round(t_elapsed, 3))

        return AnalyzeResult(
            photo_filename=filename,
            face_box=box,
            face_shape=face_shape,
            hair_type=hair_type,
            landmarks=[(int(px), int(py)) for (px, py) in pts],
            hair_roi=(rx, ry, rw, rh),
            debug=debug,
            hair_length=hair_length,
            hair_type_conf=hair_type_conf,
            hair_length_conf=hair_length_conf,
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(400, f"Processing failed: {type(e).__name__}: {e}")

@app.get("/overlay/{filename}")
def overlay(filename: str):
    path = os.path.join(MEDIA_DIR, filename)
    if not os.path.exists(path):
        raise HTTPException(404, "not found")

    bgr = imread_bgr(path)
    if bgr is None:
        raise HTTPException(400, "bad image")

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pts = detect_landmarks(np.ascontiguousarray(rgb))
    if not pts:
        raise HTTPException(422, "No face")

    # draw sampled landmarks
    for (x, y) in pts[::5]:
        cv2.circle(bgr, (x, y), 1, (0, 255, 0), -1)

    # draw hair ROI
    x, y, w, h = hair_roi_from_pts(pts, rgb)
    cv2.rectangle(bgr, (x, y), (x + w, y + h), (255, 0, 0), 2)

    out = path.rsplit(".", 1)[0] + "_ov.jpg"
    cv2.imwrite(out, bgr)
    return FileResponse(out)

@app.post("/suggest", response_model=SuggestResponse)
def suggest(req: SuggestRequest):
    styles = suggest_styles(
        req.face_shape,
        req.hair_type,
        hair_length=getattr(req, "hair_length", None),
    )
    suggestions = [
        StyleSuggestion(style_id=s["style_id"], name=s["name"], why=s["why"])
        for s in styles
    ]
    return SuggestResponse(suggestions=suggestions)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("salonai.main:app", host="127.0.0.1", port=8000, reload=True)
