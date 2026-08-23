"""
Loads the Phase 2A trained disaster image classifier (ResNet18) and runs
inference on a single image. Kept separate from the FastAPI layer so it
can also be used standalone (CLI, notebooks, batch scripts) later.
"""
import json
import os

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
MODEL_PATH = os.path.join(MODEL_DIR, "disaster_cv_classifier.pth")
CLASS_NAMES_PATH = os.path.join(MODEL_DIR, "class_names.json")

IMG_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

_model = None
_class_names = None


def _build_model(num_classes: int) -> nn.Module:
    """Must exactly match the architecture used during training in Kaggle."""
    model = models.resnet18(weights=None)
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.fc.in_features, num_classes)
    )
    return model


def load_model():
    """Loads the model + class names once and caches them (lazy singleton)."""
    global _model, _class_names

    if _model is not None:
        return _model, _class_names

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model weights not found at {MODEL_PATH}. "
            "Copy disaster_cv_classifier.pth into the models/ folder."
        )
    if not os.path.exists(CLASS_NAMES_PATH):
        raise FileNotFoundError(
            f"Class names file not found at {CLASS_NAMES_PATH}. "
            "Copy class_names.json into the models/ folder."
        )

    with open(CLASS_NAMES_PATH, "r") as f:
        _class_names = json.load(f)

    model = _build_model(num_classes=len(_class_names))
    state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    _model = model
    print(f"Loaded disaster CV classifier | classes={_class_names} | device={DEVICE}")
    return _model, _class_names


def predict_image(image: Image.Image) -> dict:
    """
    Runs inference on a single PIL image.
    Returns predicted class, confidence, and full per-class probability breakdown.
    """
    model, class_names = load_model()

    image = image.convert("RGB")
    tensor = _eval_transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]

    pred_idx = int(torch.argmax(probs).item())
    confidence = float(probs[pred_idx].item())

    return {
        "predicted_class": class_names[pred_idx],
        "confidence": round(confidence, 4),
        "all_probabilities": {
            class_names[i]: round(float(probs[i].item()), 4)
            for i in range(len(class_names))
        },
    }


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python inference.py <path_to_image>")
        sys.exit(1)

    img_path = sys.argv[1]
    img = Image.open(img_path)
    result = predict_image(img)
    print(json.dumps(result, indent=2))