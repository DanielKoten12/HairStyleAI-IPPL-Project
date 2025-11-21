# tools/split_hair_length.py
from pathlib import Path
import random, shutil

ROOT = Path(r"C:\Users\WIN10\Documents\hairstyle-ai")
SRC  = ROOT / "dataset" / "hair_length"
DST  = ROOT / "dataset_splits" / "hair_length"
random.seed(42)

splits = {"train":0.7, "val":0.15, "test":0.15}
CLASSES = [p.name for p in SRC.iterdir() if p.is_dir() and not p.name.startswith("_")]

for s in splits:
    for c in CLASSES:
        (DST/s/c).mkdir(parents=True, exist_ok=True)

for c in CLASSES:
    imgs = [p for p in (SRC/c).glob("*") if p.suffix.lower() in {".jpg",".jpeg",".png",".webp",".bmp"}]
    random.shuffle(imgs)
    n = len(imgs)
    n_tr = int(n*splits["train"]); n_va = int(n*splits["val"])
    parts = {
        "train": imgs[:n_tr],
        "val":   imgs[n_tr:n_tr+n_va],
        "test":  imgs[n_tr+n_va:],
    }
    for s, lst in parts.items():
        for i, f in enumerate(lst):
            dst = DST/s/c/f"{c}_{i}{f.suffix}"
            shutil.copy2(f, dst)

print("Split done →", DST)
