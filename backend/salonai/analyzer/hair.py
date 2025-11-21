import cv2
import numpy as np
from skimage.feature import canny
from typing import Dict, Tuple

def hair_type_from_roi(rgb, roi_box) -> Tuple[str, Dict[str, float]]:
    """
    Klasifikasi tekstur rambut:
    - straight_fine        (lurus tipis / halus)
    - straight_thick       (lurus tebal / bervolume)
    - wavy_loose           (gelombang ringan)
    - wavy_defined         (gelombang tegas / bentuk S jelas)
    - curly                (ikal / spiral besar)
    - coily                (keriting rapat / afro / zig-zag ketat)

    Fitur:
    - edge_density : seberapa banyak tepi kecil (tekstur tajam)
    - curv         : tingkat 'kelokan' kontur rambut
    - texture_var  : seberapa "kasar/padat" pola rambut
    """

    x, y, w, h = roi_box
    roi = rgb[y:y+h, x:x+w]

    if roi.size == 0 or w < 5 or h < 5:
        return "straight_fine", {
            "edge_density": 0.0,
            "curv": 0.0,
            "texture_var": 0.0
        }

    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # 1. edge_density
    edges = canny(gray_blur, sigma=1.4)
    edge_density = float(edges.mean())

    # 2. curv
    contours, _ = cv2.findContours(
        (edges * 255).astype(np.uint8),
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_NONE
    )

    if contours:
        lengths = [cv2.arcLength(c, False) for c in contours if len(c) > 10]
        if lengths:
            curv = float(np.median(lengths)) / (roi.shape[1] + 1e-6)
            curv = min(curv, 10.0)
        else:
            curv = 0.0
    else:
        curv = 0.0

    # 3. texture_var
    texture_var = float(np.std(gray_blur) / 255.0)

    # Heuristik revisi:
    # - Coily / afro biasanya: tekstur_var tinggi bgt + edge_density lumayan
    #   bahkan kalau 'curv' tidak super besar di area dahi.
    if (texture_var > 0.13 and edge_density > 0.03) or \
       (edge_density > 0.10 and curv >= 1.0):
        hair_label = "coily"

    # Curly (spiral besar / ikal jelas)
    elif edge_density > 0.07 and curv >= 0.8:
        hair_label = "curly"

    # Wavy defined (S besar, jelas)
    elif edge_density > 0.05 and curv >= 0.6:
        hair_label = "wavy_defined"

    # Wavy loose (gelombang ringan)
    elif edge_density > 0.03 and curv >= 0.3:
        hair_label = "wavy_loose"

    else:
        # lurus
        if texture_var < 0.07 and edge_density < 0.02:
            hair_label = "straight_fine"
        else:
            hair_label = "straight_thick"

    debug_scores = {
        "edge_density": edge_density,
        "curv": curv,
        "texture_var": texture_var,
        "roi_w": float(w),
        "roi_h": float(h),
    }

    return hair_label, debug_scores
