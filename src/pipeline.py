from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import supervision as sv
from ultralytics import YOLO

from src import config
from src.ball_postprocess import detection_rate, postprocess_ball, select_best_ball
from src.homography_2d import PitchHomography, add_motion_columns, build_heatmap, summarize_motion
from src.possession import PossessionTracker
from src.roi_filter import PitchROIFilter
from src.team_classifier import TeamClassifier, extract_jersey_color
from src.tracker import PlayerTracker
from src.utils import convert_to_h264, create_video_writer, ensure_dir, get_video_info, read_frames, save_json
from src.visualizer import annotate_frame

POSITION_COLUMNS = ["frame", "track_id", "class_id", "team", "image_x", "image_y", "pitch_x", "pitch_y"]


def jersey_colors(frame, people):
    colors = np.full((len(people), 3), np.nan)
    for index, (box, class_id) in enumerate(zip(people.xyxy, people.class_id)):
        if class_id == config.PLAYER:
            colors[index] = extract_jersey_color(frame, box)
    return colors


def track_video(video_path, model, tracker_name, roi_polygon=None, imgsz=config.INFERENCE_IMGSZ, conf=config.DETECTION_CONF):
    info = get_video_info(video_path)
    tracker = PlayerTracker(tracker_name, frame_rate=info["fps"])
    roi_filter = PitchROIFilter(roi_polygon) if roi_polygon else None

    people_per_frame = []
    ball_raw = []

    results = model.predict(str(video_path), stream=True, imgsz=imgsz, conf=conf, verbose=False)
    for result in results:
        frame = result.orig_img
        detections = sv.Detections.from_ultralytics(result)

        people = detections[np.isin(detections.class_id, config.PERSON_CLASSES)]
        balls = detections[detections.class_id == config.BALL]

        if roi_filter is not None:
            people = roi_filter.filter(people)

        people = tracker.update(people, frame)
        people.data["color"] = jersey_colors(frame, people)

        people_per_frame.append(people)
        ball_raw.append(select_best_ball(balls))

    return {**info, "people": people_per_frame, "ball_raw": ball_raw}


def classify_teams(people_per_frame, fit_frames=config.TEAM_FIT_FRAMES):
    fit_colors = [people.data["color"] for people in people_per_frame[:fit_frames] if len(people) > 0]
    all_colors = [people.data["color"] for people in people_per_frame if len(people) > 0]
    all_ids = [people.tracker_id for people in people_per_frame if len(people) > 0]

    if not fit_colors:
        return {}

    fit_colors = np.concatenate(fit_colors)
    if (~np.isnan(fit_colors).any(axis=1)).sum() < 2:
        return {}

    classifier = TeamClassifier(n_teams=2).fit(fit_colors)
    return classifier.assign_tracks(np.concatenate(all_ids), np.concatenate(all_colors))


def compute_possession(people_per_frame, ball, track_teams):
    tracker = PossessionTracker()
    owners, percentages = [], []

    for people, ball_point in zip(people_per_frame, ball[["x", "y"]].to_numpy()):
        players = people[people.class_id == config.PLAYER]
        if len(players) > 0:
            feet = players.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
            teams = np.array([track_teams.get(int(track_id), -1) for track_id in players.tracker_id])
        else:
            feet, teams = np.empty((0, 2)), np.empty(0, dtype=int)

        owners.append(tracker.update(ball_point, feet, teams))
        percentages.append(tracker.percentages())

    return owners, percentages


def build_positions(people_per_frame, track_teams, homography=None):
    rows = []
    for frame_index, people in enumerate(people_per_frame):
        if len(people) == 0:
            continue

        feet = people.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
        pitch_points = homography.transform(feet) if homography is not None else np.full_like(feet, np.nan)

        for track_id, class_id, foot, point in zip(people.tracker_id, people.class_id, feet, pitch_points):
            rows.append([
                frame_index,
                int(track_id),
                int(class_id),
                track_teams.get(int(track_id), -1),
                float(foot[0]),
                float(foot[1]),
                float(point[0]),
                float(point[1]),
            ])

    return pd.DataFrame(rows, columns=POSITION_COLUMNS)


def analyze_video(video_path, weights, tracker_name, pitch_config, imgsz=config.INFERENCE_IMGSZ):
    model = YOLO(str(weights))
    tracking = track_video(video_path, model, tracker_name, pitch_config.get("roi_polygon"), imgsz)

    ball = postprocess_ball(tracking["ball_raw"])
    track_teams = classify_teams(tracking["people"])
    owners, possession = compute_possession(tracking["people"], ball, track_teams)

    corners = pitch_config.get("pitch_corners")
    homography = PitchHomography(corners) if corners else None

    positions = build_positions(tracking["people"], track_teams, homography)
    if homography is not None:
        positions = add_motion_columns(positions, tracking["fps"])

    return {
        **tracking,
        "tracker": tracker_name,
        "ball": ball,
        "track_teams": track_teams,
        "owners": owners,
        "possession": possession,
        "positions": positions,
        "homography": homography,
        "pitch_config": pitch_config,
    }


def render_video(video_path, analysis, output_path):
    output_path = Path(output_path)
    writer = create_video_writer(output_path, analysis["fps"], analysis["width"], analysis["height"])

    positions = analysis["positions"]
    positions_by_frame = {frame: group for frame, group in positions.groupby("frame")}
    ball_points = analysis["ball"][["x", "y"]].to_numpy()

    for frame_index, frame in enumerate(read_frames(video_path)):
        if frame_index >= len(analysis["people"]):
            break

        annotated = annotate_frame(
            frame,
            analysis["people"][frame_index],
            analysis["track_teams"],
            ball_points[frame_index],
            analysis["possession"][frame_index],
            positions_by_frame.get(frame_index),
            analysis["homography"],
            analysis["pitch_config"].get("roi_polygon"),
        )
        writer.write(annotated)

    writer.release()
    h264_path = output_path.with_name(f"{output_path.stem}_h264.mp4")
    convert_to_h264(output_path, h264_path)
    output_path.unlink()
    return h264_path


def save_reports(analysis, output_dir):
    output_dir = ensure_dir(output_dir)
    ball = analysis["ball"]
    positions = analysis["positions"]
    final_possession = analysis["possession"][-1] if analysis["possession"] else np.zeros(2)

    ball.to_csv(output_dir / "ball_trajectory.csv", index_label="frame")
    positions.to_csv(output_dir / "player_positions.csv", index=False)

    summary = {
        "tracker": analysis["tracker"],
        "frames": len(analysis["people"]),
        "fps": analysis["fps"],
        "unique_tracks": int(positions["track_id"].nunique()) if not positions.empty else 0,
        "ball_detection_rate_raw": round(detection_rate(ball[["raw_x", "raw_y"]]), 4),
        "ball_detection_rate_processed": round(detection_rate(ball[["x", "y"]]), 4),
        "possession_team_a": round(float(final_possession[0]), 2),
        "possession_team_b": round(float(final_possession[1]), 2),
    }
    save_json(output_dir / "summary.json", summary)

    if analysis["homography"] is not None and not positions.empty:
        summarize_motion(positions).to_csv(output_dir / "motion_summary.csv", index=False)

        players = positions[positions["class_id"] == config.PLAYER]
        for team in [0, 1]:
            points = players.loc[players["team"] == team, ["pitch_x", "pitch_y"]].to_numpy()
            cv2.imwrite(str(output_dir / f"heatmap_team_{team}.png"), build_heatmap(points))

    return summary
