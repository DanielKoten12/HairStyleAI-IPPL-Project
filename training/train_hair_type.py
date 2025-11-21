import os, json, time, copy
from pathlib import Path
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms, models
from collections import Counter

def main():
    ROOT = Path(r"C:\Users\WIN10\Documents\hairstyle-ai")
    DATA = ROOT / "dataset_splits" / "hair_type"
    OUT  = ROOT / "models"
    OUT.mkdir(parents=True, exist_ok=True)

    IMG, BATCH, EPOCHS, LR = 224, 16, 30, 3e-4
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(IMG, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.25,0.25,0.25,0.08),
        transforms.GaussianBlur(3, sigma=(0.1,1.2)),
        transforms.RandomGrayscale(p=0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((IMG, IMG)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])

    train_ds = datasets.ImageFolder(DATA/"train", transform=train_tf)
    val_ds   = datasets.ImageFolder(DATA/"val",   transform=eval_tf)
    test_ds  = datasets.ImageFolder(DATA/"test",  transform=eval_tf)

    # simpan label map idx->nama
    with open(OUT/"hair_type_labels.json","w",encoding="utf-8") as f:
        json.dump({v:k for k,v in train_ds.class_to_idx.items()}, f, ensure_ascii=False, indent=2)

    # sampler & class-weight (imbalance)
    counts = Counter(train_ds.targets)
    num_classes = len(train_ds.classes)
    class_weights = torch.tensor([1.0 / counts[i] for i in range(num_classes)], dtype=torch.float32)
    sample_weights = [class_weights[t] for t in train_ds.targets]
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)

    train_dl = DataLoader(train_ds, batch_size=BATCH, sampler=sampler, num_workers=0, pin_memory=False)
    val_dl   = DataLoader(val_ds,   batch_size=BATCH, shuffle=False, num_workers=0, pin_memory=False)
    test_dl  = DataLoader(test_ds,  batch_size=BATCH, shuffle=False, num_workers=0, pin_memory=False)

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.to(DEVICE)

    opt  = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss(weight=class_weights.to(DEVICE))
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)

    best_w = copy.deepcopy(model.state_dict()); best_acc=0.0; bad=0; patience=6

    def run(dl, train=True):
        model.train(train)
        tot, correct, loss_sum = 0, 0, 0.0
        for x,y in dl:
            x,y = x.to(DEVICE), y.to(DEVICE)
            if train: opt.zero_grad()
            out = model(x)
            loss = crit(out,y)
            if train: loss.backward(); opt.step()
            loss_sum += loss.item()*x.size(0)
            correct  += (out.argmax(1)==y).sum().item()
            tot += x.size(0)
        return loss_sum/tot, correct/tot

    for ep in range(1, EPOCHS+1):
        t0=time.time()
        tr_l,tr_a = run(train_dl, True)
        va_l,va_a = run(val_dl, False)
        sched.step(va_a)
        print(f"Epoch {ep:02d} | train {tr_l:.4f}/{tr_a:.3f} | val {va_l:.4f}/{va_a:.3f} | {time.time()-t0:.1f}s")
        if va_a>best_acc:
            best_acc, best_w, bad = va_a, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad>=patience:
                print("Early stop."); break

    model.load_state_dict(best_w)
    torch.save(model.state_dict(), OUT/"hair_type_resnet18.pt")
    print("Saved:", OUT/"hair_type_resnet18.pt")

    _, test_acc = run(test_dl, False)
    print("TEST acc =", round(test_acc,3))

    dummy = torch.randn(1,3,IMG,IMG).to(DEVICE)
    model.eval()
    torch.onnx.export(
        model, dummy, OUT/"hair_type_resnet18.onnx",
        input_names=["input"], output_names=["logits"],
        opset_version=18, do_constant_folding=True
    )
    print("Exported:", OUT/"hair_type_resnet18.onnx")

if __name__ == "__main__":
    main()
