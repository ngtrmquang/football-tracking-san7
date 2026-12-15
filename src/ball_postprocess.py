import numpy as np
import pandas as pd

from src import config


def select_best_ball(ball_detections):
    if len(ball_detections) == 0:
        return np.nan, np.nan
    best = int(np.argmax(ball_detections.confidence))
    x1, y1, x2, y2 = ball_detections.xyxy[best]
    return (x1 + x2) / 2, (y1 + y2) / 2


def remove_outliers(positions, max_jump):
    cleaned = positions.copy()
    last_point, last_index = None, None

    for index, point in enumerate(cleaned):
        if np.isnan(point).any():
            continue
        if last_point is not None:
            gap = index - last_index
            if np.linalg.norm(point - last_point) > max_jump * gap:
                cleaned[index] = np.nan
                continue
        last_point, last_index = point, index

    return cleaned


def interpolate_positions(positions, limit):
    table = pd.DataFrame(positions, columns=["x", "y"])
    table = table.interpolate(method="linear", limit=limit, limit_area="inside")
    return table.to_numpy()


def postprocess_ball(raw_positions, max_jump=config.BALL_MAX_JUMP, limit=config.BALL_INTERPOLATION_LIMIT):
    raw = np.array(raw_positions, dtype=float).reshape(-1, 2)
    filtered = remove_outliers(raw, max_jump)
    smoothed = interpolate_positions(filtered, limit)
    return pd.DataFrame({
        "raw_x": raw[:, 0],
        "raw_y": raw[:, 1],
        "filtered_x": filtered[:, 0],
        "filtered_y": filtered[:, 1],
        "x": smoothed[:, 0],
        "y": smoothed[:, 1],
    })


def detection_rate(positions):
    positions = np.asarray(positions, dtype=float).reshape(-1, 2)
    if len(positions) == 0:
        return 0.0
    return float(np.mean(~np.isnan(positions).any(axis=1)))


def ball_accuracy(predicted, ground_truth, max_distance=config.BALL_MATCH_DISTANCE):
    predicted = np.asarray(predicted, dtype=float).reshape(-1, 2)
    ground_truth = np.asarray(ground_truth, dtype=float).reshape(-1, 2)
    has_ball = ~np.isnan(ground_truth).any(axis=1)
    if not has_ball.any():
        return float("nan")
    distances = np.linalg.norm(predicted[has_ball] - ground_truth[has_ball], axis=1)
    distances = np.nan_to_num(distances, nan=np.inf)
    return float(np.mean(distances < max_distance))
