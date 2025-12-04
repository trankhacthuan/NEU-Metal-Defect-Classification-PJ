from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
import torch
from PIL import Image
import torchvision.transforms.functional as F
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

app = FastAPI()

# ====== ĐƯỜNG DẪN ======
MODEL_PATH = r"D:\Downloads\ojt\fasterrcnn_best (1).pth"

# ===== LOAD MODEL =====
try:
    checkpoint = torch.load(MODEL_PATH, map_location="cpu")
except FileNotFoundError:
    raise FileNotFoundError(f"Không tìm thấy file model tại: {MODEL_PATH}")

class_names = checkpoint["class_names"]
num_classes = len(class_names) + 1

model = fasterrcnn_resnet50_fpn(weights=None)
in_features = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    img = Image.open(file.file).convert("RGB")

    with torch.no_grad():
        outputs = model([F.to_tensor(img)])[0]

    boxes = outputs["boxes"].tolist()
    labels = outputs["labels"].tolist()
    scores = outputs["scores"].tolist()

    results = []
    for b, l, s in zip(boxes, labels, scores):
        results.append({
            "box": b,
            "label": class_names[l - 1],
            "score": float(s)
        })

    return JSONResp
