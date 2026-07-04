"""
CrewAI Tool: Medical Scan Analyzer

Wraps the trained Swin Transformer model as a callable tool
that CrewAI agents can invoke to classify chest CT scan images.
"""
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import swin_t
from PIL import Image
from crewai.tools import tool
from pathlib import Path

from config import MODEL_CHECKPOINT, IMAGE_SIZE, NUM_CLASSES, DEVICE

# ============================================================
# Load the trained model once at module import time
# ============================================================
_model = None
_idx_to_class = None


def _load_model():
    """Load the trained Swin model from checkpoint (lazy initialization)."""
    global _model, _idx_to_class

    if _model is not None:
        return _model, _idx_to_class

    if not MODEL_CHECKPOINT.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found at {MODEL_CHECKPOINT}. "
            f"Run train_swin.py first!"
        )

    print(f"🧠 Loading Swin model from {MODEL_CHECKPOINT}...")

    # Build model architecture
    model = swin_t(weights=None)
    in_features = model.head.in_features
    model.head = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, NUM_CLASSES),
    )

    # Load trained weights
    checkpoint = torch.load(MODEL_CHECKPOINT, map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(DEVICE)
    model.eval()

    idx_to_class = checkpoint.get("idx_to_class", {
        0: "adenocarcinoma",
        1: "large.cell.carcinoma",
        2: "normal",
        3: "squamous.cell.carcinoma",
    })

    _model = model
    _idx_to_class = idx_to_class

    print(f"✅ Model loaded successfully on {DEVICE}")
    return model, idx_to_class


# Preprocessing transform (must match eval transform from training)
_eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


@tool("Medical Scan Analyzer")
def analyze_medical_scan(image_path: str) -> str:
    """
    Analyze a chest CT scan image to detect cancer pathologies.
    Uses a fine-tuned Swin Transformer model trained on clinical chest CT data.
    Input must be a valid file path to a CT scan image (.jpg, .png, etc.).
    Returns classification results with confidence scores for all pathology classes.
    """
    # Validate input path
    path = Path(image_path.strip().strip('"').strip("'"))
    if not path.exists():
        return f"ERROR: Image file not found at '{image_path}'. Please provide a valid file path."

    try:
        # Load model
        model, idx_to_class = _load_model()

        # Load and preprocess image
        image = Image.open(str(path)).convert("RGB")
        input_tensor = _eval_transform(image).unsqueeze(0).to(DEVICE)

        # Run inference
        with torch.no_grad():
            with torch.amp.autocast(device_type="cuda" if DEVICE.type == "cuda" else "cpu"):
                logits = model(input_tensor)

        # Get probabilities
        probabilities = torch.nn.functional.softmax(logits[0], dim=0)

        # Sort by confidence (descending)
        sorted_probs, sorted_indices = torch.sort(probabilities, descending=True)

        # Build result string
        results = []
        primary_class = idx_to_class[sorted_indices[0].item()]
        primary_conf = sorted_probs[0].item() * 100

        results.append(f"PRIMARY DETECTION: {primary_class} (Confidence: {primary_conf:.1f}%)")
        results.append("")
        results.append("Full Classification Breakdown:")

        for i in range(len(sorted_indices)):
            cls_name = idx_to_class[sorted_indices[i].item()]
            conf = sorted_probs[i].item() * 100
            bar = "█" * int(conf / 5)
            results.append(f"  {cls_name:30s}: {conf:5.1f}% {bar}")

        results.append("")

        # Clinical flag
        if primary_class != "normal":
            results.append(f"⚠️  ABNORMALITY DETECTED: {primary_class}")
            results.append(f"    Recommendation: Further clinical evaluation required.")
            if primary_conf < 70:
                results.append(f"    Note: Confidence is below 70% — consider additional imaging.")
        else:
            results.append(f"✅ No significant pathology detected.")
            results.append(f"   Confidence in normal classification: {primary_conf:.1f}%")

        return "\n".join(results)

    except Exception as e:
        return f"ERROR during analysis: {str(e)}"
