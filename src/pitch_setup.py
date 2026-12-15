from pathlib import Path

import cv2

from src import config
from src.homography_2d import PITCH_HEIGHT, PITCH_WIDTH, PitchHomography
from src.utils import load_json, read_frame, save_json
from src.visualizer import draw_polygon


def pitch_config_path(video_path):
    return config.PITCH_CONFIG_DIR / f"{Path(video_path).stem}.json"


def load_pitch_config(path):
    path = Path(path)
    if not path.exists():
        print(f"No pitch config found at {path}. ROI filter and minimap are disabled.")
        return {}
    return load_json(path)


def save_pitch_config(path, roi_polygon, pitch_corners):
    data = {"roi_polygon": roi_polygon, "pitch_corners": pitch_corners}
    save_json(path, data)
    print(f"Pitch config saved to {path}")
    return data


def preview_pitch_config(video_path, pitch_config, frame_index=0):
    frame = read_frame(video_path, frame_index)

    if pitch_config.get("roi_polygon"):
        draw_polygon(frame, pitch_config["roi_polygon"])

    corner_names = ["TL", "TR", "BR", "BL"]
    for name, (x, y) in zip(corner_names, pitch_config.get("pitch_corners", [])):
        cv2.circle(frame, (int(x), int(y)), 10, (0, 0, 255), -1)
        cv2.putText(frame, name, (int(x) + 12, int(y) - 12), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

    return frame


def warp_preview(video_path, pitch_config, frame_index=0):
    frame = read_frame(video_path, frame_index)
    homography = PitchHomography(pitch_config["pitch_corners"])
    return cv2.warpPerspective(frame, homography.matrix, (PITCH_WIDTH, PITCH_HEIGHT))
