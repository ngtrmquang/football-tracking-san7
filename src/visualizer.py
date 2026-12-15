from pathlib import Path

import cv2
import numpy as np

from src import config
from src.homography_2d import draw_pitch

FONT = cv2.FONT_HERSHEY_SIMPLEX
TEAM_COLORS = {0: (235, 140, 50), 1: (60, 60, 235)}
TEAM_NAMES = {0: "Team A", 1: "Team B"}
GOALKEEPER_COLOR = (0, 215, 255)
REFEREE_COLOR = (40, 40, 40)
UNKNOWN_COLOR = (200, 200, 200)
BALL_COLOR = (255, 255, 255)
ROI_COLOR = (0, 255, 255)
MINIMAP_WIDTH = 420


def person_color(class_id, team):
    if class_id == config.GOALKEEPER:
        return GOALKEEPER_COLOR
    if class_id == config.REFEREE:
        return REFEREE_COLOR
    return TEAM_COLORS.get(team, UNKNOWN_COLOR)


def draw_polygon(canvas, polygon):
    points = np.array(polygon, dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(canvas, [points], isClosed=True, color=ROI_COLOR, thickness=2)


def draw_ellipse(canvas, box, color):
    x1, y1, x2, y2 = box
    center = (int((x1 + x2) / 2), int(y2))
    width = max(int(x2 - x1), 10)
    cv2.ellipse(canvas, center, (width // 2 + 4, width // 6 + 2), 0, -45, 235, color, 2, cv2.LINE_AA)


def draw_label(canvas, box, text, color):
    x1, _, x2, y2 = box
    (text_width, text_height), _ = cv2.getTextSize(text, FONT, 0.5, 1)
    left = int((x1 + x2) / 2 - text_width / 2)
    top = int(y2 + 10)
    cv2.rectangle(canvas, (left - 4, top), (left + text_width + 4, top + text_height + 8), color, -1)
    cv2.putText(canvas, text, (left, top + text_height + 3), FONT, 0.5, (0, 0, 0), 1, cv2.LINE_AA)


def draw_ball(canvas, point):
    x, y = int(point[0]), int(point[1])
    triangle = np.array([[x, y - 12], [x - 9, y - 28], [x + 9, y - 28]], dtype=np.int32)
    cv2.drawContours(canvas, [triangle], 0, BALL_COLOR, -1)
    cv2.drawContours(canvas, [triangle], 0, (0, 0, 0), 2)


def draw_possession_bar(canvas, percentages, x=40, y=40, width=420, height=30):
    cv2.rectangle(canvas, (x - 12, y - 12), (x + width + 12, y + height + 46), (255, 255, 255), -1)

    total = float(np.sum(percentages))
    team_a_width = int(width * percentages[0] / 100) if total > 0 else width // 2
    cv2.rectangle(canvas, (x, y), (x + team_a_width, y + height), TEAM_COLORS[0], -1)
    cv2.rectangle(canvas, (x + team_a_width, y), (x + width, y + height), TEAM_COLORS[1], -1)

    text = f"{TEAM_NAMES[0]} {percentages[0]:.0f}%   {TEAM_NAMES[1]} {percentages[1]:.0f}%"
    cv2.putText(canvas, text, (x, y + height + 30), FONT, 0.7, (0, 0, 0), 2, cv2.LINE_AA)


def draw_minimap(canvas, frame_positions, ball_point=None, width=MINIMAP_WIDTH):
    pitch = draw_pitch()

    if frame_positions is not None:
        for row in frame_positions.itertuples():
            if np.isnan(row.pitch_x) or np.isnan(row.pitch_y):
                continue
            center = (int(row.pitch_x), int(row.pitch_y))
            cv2.circle(pitch, center, 9, person_color(row.class_id, row.team), -1)
            cv2.circle(pitch, center, 9, (0, 0, 0), 2)

    if ball_point is not None and not np.isnan(ball_point).any():
        cv2.circle(pitch, (int(ball_point[0]), int(ball_point[1])), 6, BALL_COLOR, -1)
        cv2.circle(pitch, (int(ball_point[0]), int(ball_point[1])), 6, (0, 0, 0), 2)

    height = int(pitch.shape[0] * width / pitch.shape[1])
    minimap = cv2.resize(pitch, (width, height))
    top = canvas.shape[0] - height - 20
    left = canvas.shape[1] - width - 20
    region = canvas[top:top + height, left:left + width]
    canvas[top:top + height, left:left + width] = cv2.addWeighted(region, 0.2, minimap, 0.8, 0)


def annotate_frame(
    frame,
    people,
    track_teams,
    ball_point,
    possession,
    frame_positions=None,
    homography=None,
    roi_polygon=None,
):
    canvas = frame.copy()

    if roi_polygon:
        draw_polygon(canvas, roi_polygon)

    speeds = {}
    if frame_positions is not None and "speed_kmh" in frame_positions:
        speeds = dict(zip(frame_positions["track_id"], frame_positions["speed_kmh"]))

    for box, class_id, track_id in zip(people.xyxy, people.class_id, people.tracker_id):
        track_id = int(track_id)
        color = person_color(class_id, track_teams.get(track_id, -1))
        label = f"{track_id}"
        if track_id in speeds and not np.isnan(speeds[track_id]):
            label = f"{track_id} | {speeds[track_id]:.0f} km/h"
        draw_ellipse(canvas, box, color)
        draw_label(canvas, box, label, color)

    if not np.isnan(ball_point).any():
        draw_ball(canvas, ball_point)

    draw_possession_bar(canvas, possession)

    if homography is not None:
        ball_on_pitch = None
        if not np.isnan(ball_point).any():
            ball_on_pitch = homography.transform([ball_point])[0]
        draw_minimap(canvas, frame_positions, ball_on_pitch)

    return canvas


def draw_yolo_labels(image, label_path):
    canvas = image.copy()
    height, width = canvas.shape[:2]
    class_colors = [TEAM_COLORS[0], GOALKEEPER_COLOR, REFEREE_COLOR, BALL_COLOR]

    for line in Path(label_path).read_text().splitlines():
        if not line.strip():
            continue
        class_id, x, y, w, h = line.split()
        class_id = int(class_id)
        x, y, w, h = float(x) * width, float(y) * height, float(w) * width, float(h) * height
        top_left = (int(x - w / 2), int(y - h / 2))
        bottom_right = (int(x + w / 2), int(y + h / 2))
        cv2.rectangle(canvas, top_left, bottom_right, class_colors[class_id], 2)
        cv2.putText(canvas, config.CLASS_NAMES[class_id], (top_left[0], top_left[1] - 5), FONT, 0.5, class_colors[class_id], 1)

    return canvas
