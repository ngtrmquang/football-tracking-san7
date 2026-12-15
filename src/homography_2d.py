import cv2
import numpy as np
import pandas as pd

from src import config

PITCH_WIDTH = config.PITCH_LENGTH_M * config.PITCH_SCALE
PITCH_HEIGHT = config.PITCH_WIDTH_M * config.PITCH_SCALE
LINE_COLOR = (255, 255, 255)
GRASS_COLOR = (60, 140, 60)


class PitchHomography:
    def __init__(self, image_corners):
        source = np.array(image_corners, dtype=np.float32)
        target = np.array([
            [0, 0],
            [PITCH_WIDTH, 0],
            [PITCH_WIDTH, PITCH_HEIGHT],
            [0, PITCH_HEIGHT],
        ], dtype=np.float32)
        self.matrix = cv2.getPerspectiveTransform(source, target)

    def transform(self, points):
        points = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
        if len(points) == 0:
            return np.empty((0, 2), dtype=np.float32)
        return cv2.perspectiveTransform(points, self.matrix).reshape(-1, 2)


def draw_pitch():
    scale = config.PITCH_SCALE
    pitch = np.full((PITCH_HEIGHT, PITCH_WIDTH, 3), GRASS_COLOR, dtype=np.uint8)

    cv2.rectangle(pitch, (0, 0), (PITCH_WIDTH - 1, PITCH_HEIGHT - 1), LINE_COLOR, 2)
    cv2.line(pitch, (PITCH_WIDTH // 2, 0), (PITCH_WIDTH // 2, PITCH_HEIGHT), LINE_COLOR, 2)
    cv2.circle(pitch, (PITCH_WIDTH // 2, PITCH_HEIGHT // 2), 6 * scale, LINE_COLOR, 2)

    box_depth, box_width = 9 * scale, 20 * scale
    top = (PITCH_HEIGHT - box_width) // 2
    cv2.rectangle(pitch, (0, top), (box_depth, top + box_width), LINE_COLOR, 2)
    cv2.rectangle(pitch, (PITCH_WIDTH - box_depth, top), (PITCH_WIDTH - 1, top + box_width), LINE_COLOR, 2)
    return pitch


def add_motion_columns(positions, fps, window=config.SPEED_WINDOW):
    if positions.empty:
        return positions.assign(speed_kmh=pd.Series(dtype=float), distance_m=pd.Series(dtype=float))

    groups = []
    for _, group in positions.groupby("track_id"):
        group = group.sort_values("frame").copy()
        x = group["pitch_x"].rolling(window, min_periods=1).mean() / config.PITCH_SCALE
        y = group["pitch_y"].rolling(window, min_periods=1).mean() / config.PITCH_SCALE

        step = np.hypot(x.diff(), y.diff()).fillna(0.0)
        frame_gap = group["frame"].diff().fillna(1.0)
        speed = step / frame_gap * fps * 3.6

        group["speed_kmh"] = speed.rolling(window, min_periods=1).mean()
        group["distance_m"] = step.cumsum()
        groups.append(group)

    return pd.concat(groups).sort_values(["frame", "track_id"]).reset_index(drop=True)


def summarize_motion(positions):
    return (
        positions.groupby("track_id")
        .agg(
            class_id=("class_id", "first"),
            team=("team", "first"),
            frames=("frame", "count"),
            distance_m=("distance_m", "max"),
            avg_speed_kmh=("speed_kmh", "mean"),
            max_speed_kmh=("speed_kmh", "max"),
        )
        .round(2)
        .reset_index()
    )


def build_heatmap(points, sigma=15):
    heat = np.zeros((PITCH_HEIGHT, PITCH_WIDTH), dtype=np.float32)
    for x, y in np.asarray(points, dtype=float).reshape(-1, 2):
        if 0 <= x < PITCH_WIDTH and 0 <= y < PITCH_HEIGHT:
            heat[int(y), int(x)] += 1

    heat = cv2.GaussianBlur(heat, (0, 0), sigmaX=sigma)
    heat = cv2.normalize(heat, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    colored = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
    return cv2.addWeighted(draw_pitch(), 0.5, colored, 0.5, 0)
