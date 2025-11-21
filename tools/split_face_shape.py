import os, shutil, random, math

SRC = r"C:\Users\WIN10\Documents\hairstyle-ai\dataset\face_shape"
DST = r"C:\Users\WIN10\Documents\hairstyle-ai\dataset_splits\face_shape"
CLASSES = ["oval","bulat","kotak","hati","panjang"]  # tambah "segitiga" kalau ada
SPLIT = (0.7, 0.15, 0.15)
EXTS = (".jpg",".jpeg",".png",".bmp",".webp")

for part in ["train","val","test"]:
    for c in CLASSES:
        os.makedirs(os.path.join(DST, part, c), exist_ok=True)

for c in CLASSES:
    src = os.path.join(SRC, c)
    if not os.path.isdir(src): 
        print("skip:", c); continue
    files = [f for f in os.listdir(src) if f.lower().endswith(EXTS)]
    random.shuffle(files)
    n = len(files)
    n_train = math.floor(SPLIT[0]*n)
    n_val   = math.floor(SPLIT[1]*n)
    splits = {
        "train": files[:n_train],
        "val":   files[n_train:n_train+n_val],
        "test":  files[n_train+n_val:]
    }
    for part, flist in splits.items():
        for f in flist:
            shutil.copy2(os.path.join(src,f), os.path.join(DST, part, c, f))
    print(f"{c}: {n} → train {len(splits['train'])}, val {len(splits['val'])}, test {len(splits['test'])}")
print("Done.")
