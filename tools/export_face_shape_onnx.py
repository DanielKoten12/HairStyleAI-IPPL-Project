import torch, json
from pathlib import Path
from torchvision import models
import os

ROOT = Path(r"C:\Users\WIN10\Documents\hairstyle-ai")
OUT  = ROOT / "models"
IMG_SIZE = 224
DEVICE = "cpu"  # export di CPU

# load label map (sudah dibuat saat training)
labels_json = OUT / "face_shape_labels.json"
with open(labels_json, "r", encoding="utf-8") as f:
    idx_to_class = json.load(f)

num_classes = len(idx_to_class)

# siapkan arsitektur dan load checkpoint
model = models.resnet18(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
ckpt = torch.load(OUT/"face_shape_resnet18.pt", map_location=DEVICE)
model.load_state_dict(ckpt)
model.eval()

# export ONNX
dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
onnx_path = OUT / "face_shape_resnet18.onnx"
torch.onnx.export(
    model, dummy, onnx_path,
    input_names=["input"], output_names=["logits"],
    opset_version=17, do_constant_folding=True,
    dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}
)
print("Exported:", onnx_path)
