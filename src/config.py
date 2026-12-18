"""Đường dẫn, hằng số, hyperparameter mặc định cho bài toán Object Detection."""
from pathlib import Path

# --- Đường dẫn ---
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "outputs"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
FIGURE_DIR = OUTPUT_DIR / "figures"
LOG_DIR = OUTPUT_DIR / "logs"

for d in (DATA_DIR, CHECKPOINT_DIR, FIGURE_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)

# --- Seed ---
SEED = 42

# --- Dữ liệu demo: PennFudan Pedestrian ---
PENN_FUDAN_URL = "https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip"
PENN_FUDAN_DIR = DATA_DIR / "PennFudanPed"
CLASS_NAMES = ["__background__", "person"]
NUM_CLASSES = len(CLASS_NAMES)

# --- Model ---
MODEL_NAME = "fasterrcnn"  # "fasterrcnn" hoặc "retinanet"

# --- Huấn luyện ---
BATCH_SIZE = 2
VAL_SPLIT = 0.2
EPOCHS = 10
LR = 5e-3
MOMENTUM = 0.9
WEIGHT_DECAY = 5e-4
LR_STEP_SIZE = 5
LR_GAMMA = 0.1

# --- Đánh giá / demo ---
IOU_THRESHOLD = 0.5
SCORE_THRESHOLD = 0.5
