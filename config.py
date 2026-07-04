"""
Central configuration for the Multi-Agent Medical CT Scan Analysis System.
All paths, hyperparameters, and class labels are defined here.
"""
import os
import torch
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# ============================================================
# PATHS
# ============================================================
PROJECT_ROOT = Path(__file__).parent.resolve()
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "output"
PATIENT_DATA_DIR = PROJECT_ROOT / "patient_data"

# Ensure directories exist
MODELS_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)
PATIENT_DATA_DIR.mkdir(exist_ok=True)

# Model checkpoint path
MODEL_CHECKPOINT = MODELS_DIR / "swin_chest_ct.pth"

# ============================================================
# DATASET
# ============================================================
KAGGLE_DATASET = "mohamedhanyyy/chest-ctscan-images"

# Class labels (must match folder names in the dataset)
CLASS_NAMES = [
    "adenocarcinoma",
    "large.cell.carcinoma",
    "normal",
    "squamous.cell.carcinoma",
]
NUM_CLASSES = len(CLASS_NAMES)

# ============================================================
# TRAINING HYPERPARAMETERS
# ============================================================
IMAGE_SIZE = 224
BATCH_SIZE = 4
NUM_EPOCHS = 10
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
GRADIENT_ACCUMULATION_STEPS = 2  # Effective batch size = 16
NUM_WORKERS = 2

# Freeze early layers of Swin to save VRAM
FREEZE_STAGES = 2  # Freeze first 2 of 4 stages

# ============================================================
# DEVICE
# ============================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
# API KEYS
# ============================================================
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
KAGGLE_KEY = os.getenv("KAGGLE_KEY", "")
