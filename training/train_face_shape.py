import os, json, time, copy
from pathlib import Path

import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

def main():
    ROOT = Path(r"C:\Users\WIN10\Documents\hairstyle-ai")
    DATA = ROOT / "dataset_splits" / "face_shape"
    OUT  = ROOT / "models"
    OUT.mkdir(parents=True, exist_ok=True)

    IMG_SIZE = 224
    BATCH = 16
    EPOCHS = 15
    LR = 3e-4
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # --- transforms
    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ColorJitter(0.1,0.1,0.1,0.05),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])

    train_ds = datasets.ImageFolder(DATA/"train", transform=train_tf)
    val_ds   = datasets.ImageFolder(DATA/"val",   transform=eval_tf)
    test_ds  = datasets.ImageFolder(DATA/"test",  transform=eval_tf)

    # >>> Windows-safe: num_workers = 0
    workers = 0 if os.name == "nt" else 2

    train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True,  num_workers=workers, pin_memory=True)
    val_dl   = DataLoader(val_ds,   batch_size=BATCH, shuffle=False, num_workers=workers, pin_memory=True)
    test_dl  = DataLoader(test_ds,  batch_size=BATCH, shuffle=False, num_workers=workers, pin_memory=True)

    # simpan label index -> nama folder (Indonesia)
    idx_to_class = {v:k for k,v in train_ds.class_to_idx.items()}
    with open(OUT/"face_shape_labels.json","w",encoding="utf-8") as f:
        json.dump(idx_to_class, f, ensure_ascii=False, indent=2)

    # --- model
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, len(train_ds.classes))
    model.to(DEVICE)

    opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    best_w = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    patience = 4
    bad = 0

    def run_epoch(dl, train=True):
        model.train(train)
        total, correct, loss_sum = 0, 0, 0.0
        for x,y in dl:
            x,y = x.to(DEVICE), y.to(DEVICE)
            if train:
                opt.zero_grad()
            logits = model(x)
            loss = crit(logits, y)
            if train:
                loss.backward()
                opt.step()
            loss_sum += loss.item()*x.size(0)
            preds = logits.argmax(1)
            correct += (preds==y).sum().item()
            total += x.size(0)
        return loss_sum/total, correct/total

    for epoch in range(1, EPOCHS+1):
        t0=time.time()
        tr_loss, tr_acc = run_epoch(train_dl, True)
        va_loss, va_acc = run_epoch(val_dl, False)
        dt=time.time()-t0
        print(f"Epoch {epoch:02d} | train {tr_loss:.4f}/{tr_acc:.3f} | val {va_loss:.4f}/{va_acc:.3f} | {dt:.1f}s")

        if va_acc > best_acc:
            best_acc = va_acc
            best_w = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                print("Early stop.")
                break

    # save best
    model.load_state_dict(best_w)
    (OUT/"").mkdir(exist_ok=True, parents=True)
    torch.save(model.state_dict(), OUT/"face_shape_resnet18.pt")
    print("Saved:", OUT/"face_shape_resnet18.pt")

    # eval on test
    test_loss, test_acc = run_epoch(test_dl, False)
    print(f"TEST acc = {test_acc:.3f}")

    # export ONNX
    dummy = torch.randn(1,3,IMG_SIZE,IMG_SIZE, device=DEVICE)
    onnx_path = OUT/"face_shape_resnet18.onnx"
    torch.onnx.export(
        model, dummy, onnx_path,
        input_names=["input"], output_names=["logits"],
        opset_version=17, do_constant_folding=True,
        dynamic_axes={"input":{0:"batch"}, "logits":{0:"batch"}}
    )
    print("Exported ONNX:", onnx_path)

if __name__ == "__main__":
    # (opsional) untuk berjaga-jaga di Windows
    # import torch.multiprocessing as mp
    # mp.set_start_method("spawn", force=True)
    main()
