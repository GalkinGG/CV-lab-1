import os
import sys
import torch

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

DATA_DIR = os.environ.get(
    "DVM_DATA_DIR",
    r"C:\Users\megab\PycharmProjects\CV\cars_data\confirmed_fronts",
)

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(PROJECT_DIR, "outputs")
CHECKPOINT_DIR = os.path.join(PROJECT_DIR, "checkpoints")

SEED = 42

IMG_SIZE = 224
RESIZE_SIZE = 256

EXCLUDE_COLORS = {"Unlisted", "Multicolour"}

MIN_CLASS_COUNT = 500

MAX_PER_CLASS = 6000

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

MODEL_CONFIGS = {
    "myresnet_scratch": {
        "epochs": 30,
        "lr": 0.05,
        "weight_decay": 5e-4,
        "batch_size": 96,
        "optimizer": "sgd",
        "pretrained": False,
    },
    "resnet50_pretrained": {
        "epochs": 12,
        "lr": 3e-4,
        "weight_decay": 1e-4,
        "batch_size": 48,
        "optimizer": "adamw",
        "pretrained": True,
    },
    "mobilenetv2_pretrained": {
        "epochs": 12,
        "lr": 5e-4,
        "weight_decay": 1e-4,
        "batch_size": 96,
        "optimizer": "adamw",
        "pretrained": True,
    },
}

NUM_WORKERS = 6

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ensure_dirs():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
