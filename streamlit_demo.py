import streamlit as st
import torch
from PIL import Image, ImageDraw, ImageFont
import torchvision.transforms.functional as F
from torchvision.models.detection import fasterrcnn_resnet50_fpn

# ========= LOAD MODEL =========
MODEL_PATH = r"D:\Downloads\ojt\fasterrcnn_best (1).pth"

@st.cache_resource
def load_model():
    checkpoint = torch.load(MODEL_PATH, map_location="cpu")

    class_names = checkpoint["class_names"]
    num_classes = len(class_names) + 1

    model = fasterrcnn_resnet50_fpn(weights=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features

    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, class_names

model, class_names = load_model()

st.title("🔍 NEU Surface Defect Detection Demo (Faster R-CNN)")
uploaded = st.file_uploader("Upload ảnh", type=["jpg", "png", "jpeg"])

score_threshold = st.slider("Confidence threshold", 0.1, 0.9, 0.5)

if uploaded:
    img = Image.open(uploaded).convert("RGB")
    st.image(img, caption="Ảnh gốc", use_column_width=True)

    # === Predict ===
    with torch.no_grad():
        prediction = model([F.to_tensor(img)])[0]

    boxes = prediction["boxes"]
    labels = prediction["labels"]
    scores = prediction["scores"]

    draw = ImageDraw.Draw(img)

    for box, label, score in zip(boxes, labels, scores):
        if score < score_threshold:
            continue

        x1, y1, x2, y2 = box
        cls_name = class_names[label - 1]
        color = "red"

        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        draw.text((x1, y1), f"{cls_name} {score:.2f}", fill=color)

    st.image(img, caption="Kết quả dự đoán", use_column_width=True)
