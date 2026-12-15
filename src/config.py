import os
from pathlib import Path

PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", "/content/drive/MyDrive/football-7v7-tracking"))

DATA_DIR = PROJECT_ROOT / "data"
RAW_VIDEO_DIR = DATA_DIR / "raw_videos"
CLIP_DIR = DATA_DIR / "clips"
FRAMES_DIR = DATA_DIR / "frames"
REJECTED_DIR = DATA_DIR / "frames_rejected"
LABELS_DIR = DATA_DIR / "labels"
DATASET_DIR = DATA_DIR / "dataset_yolo"
TRACKING_GT_DIR = DATA_DIR / "tracking_gt"
TEST_VIDEO_DIR = DATA_DIR / "test_videos"
PITCH_CONFIG_DIR = DATA_DIR / "pitch_configs"
WEIGHTS_DIR = PROJECT_ROOT / "weights"
RUNS_DIR = PROJECT_ROOT / "runs"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

LOCAL_DATASET_DIR = Path("/content/dataset_yolo")
LOCAL_WORK_DIR = Path("/content/work")

CLASS_NAMES = ["player", "goalkeeper", "referee", "ball"]
PLAYER = 0
GOALKEEPER = 1
REFEREE = 2
BALL = 3
PERSON_CLASSES = [PLAYER, GOALKEEPER, REFEREE]

COCO_PERSON = 0
COCO_BALL = 32
COCO_TO_PROJECT = {COCO_PERSON: PLAYER, COCO_BALL: BALL}

SPLITS = {
    "train": ["match1", "match2", "match3", "match4"],
    "val": ["match5"],
    "test": ["match6"],
}

EXTRACT_FPS = 1.5
BLUR_THRESHOLD = 60.0

AUTO_LABEL_MODEL = "yolo11m.pt"
AUTO_LABEL_CONF = 0.3

BASE_MODEL = "yolo11s.pt"
EPOCHS = 80
BATCH = 8
PATIENCE = 20
WORKERS = 2

DETECTION_CONF = 0.1
INFERENCE_IMGSZ = 1280
TRACKERS = ["bytetrack", "botsort", "ocsort"]

BALL_MAX_JUMP = 130
BALL_INTERPOLATION_LIMIT = 10
BALL_MATCH_DISTANCE = 15

TEAM_FIT_FRAMES = 50
POSSESSION_DISTANCE = 60

PITCH_LENGTH_M = 60
PITCH_WIDTH_M = 40
PITCH_SCALE = 10
SPEED_WINDOW = 7
