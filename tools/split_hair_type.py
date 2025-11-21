from pathlib import Path
import random, shutil

ROOT = Path(r"C:\Users\WIN10\Documents\hairstyle-ai")
SRC  = ROOT / "dataset" / "hair_type"
DST  = ROOT / "dataset_splits" / "hair_type"
random.seed(42)

splits = {"train":0.7, "val":0.15, "test":0.15}
valid_ext = {".jpg",".jpeg",".png",".webp",".bmp",".tif",".tiff"}

classes = [p.name for p in SRC.iterdir() if p.is_dir() and not p.name.startswith("_")]
for s in splits:
    for c in classes:
        (DST/s/c).mkdir(parents=True, exist_ok=True)

for c in classes:
    imgs = [p for p in (SRC/c).glob("**/*") if p.suffix.lower() in valid_ext]
    if not imgs:
        print(f"skip empty class: {c}")
        continue
    random.shuffle(imgs)
    n = len(imgs); n_tr = int(n*splits["train"]); n_va = int(n*splits["val"])
    parts = {"train": imgs[:n_tr], "val": imgs[n_tr:n_tr+n_va], "test": imgs[n_tr+n_va:]}
    for s, lst in parts.items():
        for i, f in enumerate(lst):
            dst = DST/s/c/f"{c}_{i}{f.suffix}"
            shutil.copy2(f, dst)

print("Split done →", DST)
