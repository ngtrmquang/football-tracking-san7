import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from ultralytics import YOLO

from src import config
from src.ball_postprocess import ball_accuracy, detection_rate, postprocess_ball
from src.pipeline import track_video
from src.pitch_setup import load_pitch_config, pitch_config_path
from src.utils import ensure_dir

GT_COLUMNS = ["frame", "track_id", "x", "y", "w", "h", "not_ignored", "class_id", "visibility"]
PERSON_LABELS = {"player", "goalkeeper", "referee"}
BALL_LABEL = "ball"


def setup_trackeval(repo_dir="/content/TrackEval"):
    repo_dir = Path(repo_dir)
    pattern = re.compile(r"np\.(float|int|bool)(?![0-9a-zA-Z_])")

    for path in repo_dir.rglob("*.py"):
        text = path.read_text()
        patched = pattern.sub(r"\1", text)
        if patched != text:
            path.write_text(patched)

    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))


def read_cvat_labels(sequence_dir):
    labels_path = Path(sequence_dir) / "gt" / "labels.txt"
    if labels_path.exists():
        names = [line.strip() for line in labels_path.read_text().splitlines() if line.strip()]
    else:
        names = config.CLASS_NAMES
    return {index + 1: name for index, name in enumerate(names)}


def load_cvat_gt(sequence_dir):
    gt = pd.read_csv(Path(sequence_dir) / "gt" / "gt.txt", header=None, names=GT_COLUMNS)
    if gt["frame"].min() == 0:
        gt["frame"] += 1
    gt["label"] = gt["class_id"].map(read_cvat_labels(sequence_dir))
    return gt


def write_person_gt(gt, output_path):
    persons = gt[gt["label"].isin(PERSON_LABELS)].copy()
    persons["not_ignored"] = 1
    persons["class_id"] = 1
    persons["visibility"] = 1.0
    ensure_dir(Path(output_path).parent)
    persons[GT_COLUMNS].to_csv(output_path, header=False, index=False)


def ball_gt_centers(gt, num_frames):
    centers = np.full((num_frames, 2), np.nan)
    for row in gt[gt["label"] == BALL_LABEL].itertuples():
        index = int(row.frame) - 1
        if 0 <= index < num_frames:
            centers[index] = (row.x + row.w / 2, row.y + row.h / 2)
    return centers


def write_predictions(people_per_frame, output_path):
    lines = []
    for frame_number, people in enumerate(people_per_frame, start=1):
        for (x1, y1, x2, y2), track_id, score in zip(people.xyxy, people.tracker_id, people.confidence):
            lines.append(f"{frame_number},{int(track_id)},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},{score:.4f},-1,-1,-1")
    ensure_dir(Path(output_path).parent)
    Path(output_path).write_text("\n".join(lines))


def run_trackeval(gt_root, trackers_root, sequence_lengths, run_names):
    import trackeval

    eval_config = trackeval.Evaluator.get_default_eval_config()
    eval_config.update({
        "USE_PARALLEL": False,
        "PRINT_RESULTS": False,
        "PRINT_CONFIG": False,
        "TIME_PROGRESS": False,
        "OUTPUT_SUMMARY": False,
        "OUTPUT_DETAILED": False,
        "PLOT_CURVES": False,
    })

    dataset_config = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    dataset_config.update({
        "GT_FOLDER": str(gt_root),
        "TRACKERS_FOLDER": str(trackers_root),
        "TRACKERS_TO_EVAL": run_names,
        "CLASSES_TO_EVAL": ["pedestrian"],
        "BENCHMARK": "Football7v7",
        "SPLIT_TO_EVAL": "test",
        "SKIP_SPLIT_FOL": True,
        "SEQ_INFO": sequence_lengths,
        "PRINT_CONFIG": False,
    })

    metric_config = {"THRESHOLD": 0.5, "PRINT_CONFIG": False}
    metrics = [
        trackeval.metrics.HOTA(),
        trackeval.metrics.CLEAR(metric_config),
        trackeval.metrics.Identity(metric_config),
    ]

    evaluator = trackeval.Evaluator(eval_config)
    dataset = trackeval.datasets.MotChallenge2DBox(dataset_config)
    results, _ = evaluator.evaluate([dataset], metrics)

    rows = []
    for name in run_names:
        combined = results["MotChallenge2DBox"][name]["COMBINED_SEQ"]["pedestrian"]
        rows.append({
            "run": name,
            "HOTA": round(float(np.mean(combined["HOTA"]["HOTA"])) * 100, 2),
            "MOTA": round(float(combined["CLEAR"]["MOTA"]) * 100, 2),
            "IDF1": round(float(combined["Identity"]["IDF1"]) * 100, 2),
            "ID_Switches": int(combined["CLEAR"]["IDSW"]),
            "FP": int(combined["CLEAR"]["CLR_FP"]),
            "FN": int(combined["CLEAR"]["CLR_FN"]),
        })
    return pd.DataFrame(rows)


def evaluate_tracking_runs(weights, sequences, runs, work_dir=config.LOCAL_WORK_DIR / "trackeval", imgsz=config.INFERENCE_IMGSZ):
    model = YOLO(str(weights))
    gt_root = Path(work_dir) / "gt"
    trackers_root = Path(work_dir) / "trackers"
    sequence_lengths = {}

    for sequence in sequences:
        video_path = config.TEST_VIDEO_DIR / f"{sequence}.mp4"
        gt = load_cvat_gt(config.TRACKING_GT_DIR / sequence)
        write_person_gt(gt, gt_root / sequence / "gt" / "gt.txt")
        roi_polygon = load_pitch_config(pitch_config_path(video_path)).get("roi_polygon")

        for run in runs:
            polygon = roi_polygon if run["use_roi"] else None
            output = track_video(video_path, model, run["tracker"], polygon, imgsz)
            write_predictions(output["people"], trackers_root / run["name"] / "data" / f"{sequence}.txt")
            sequence_lengths[sequence] = max(len(output["people"]), int(gt["frame"].max()))
            print(f"Done: {sequence} | {run['name']}")

    return run_trackeval(gt_root, trackers_root, sequence_lengths, [run["name"] for run in runs])


def compare_trackers(weights, sequences, trackers=config.TRACKERS, use_roi=True):
    runs = [{"name": tracker, "tracker": tracker, "use_roi": use_roi} for tracker in trackers]
    return evaluate_tracking_runs(weights, sequences, runs)


def roi_ablation(weights, sequences, tracker="botsort"):
    runs = [
        {"name": f"{tracker}_without_roi", "tracker": tracker, "use_roi": False},
        {"name": f"{tracker}_with_roi", "tracker": tracker, "use_roi": True},
    ]
    return evaluate_tracking_runs(weights, sequences, runs, work_dir=config.LOCAL_WORK_DIR / "trackeval_roi")


def ball_ablation(weights, sequences, tracker="bytetrack", imgsz=config.INFERENCE_IMGSZ):
    model = YOLO(str(weights))
    raw_points, processed_points, gt_points = [], [], []

    for sequence in sequences:
        video_path = config.TEST_VIDEO_DIR / f"{sequence}.mp4"
        output = track_video(video_path, model, tracker, None, imgsz)
        ball = postprocess_ball(output["ball_raw"])
        gt = load_cvat_gt(config.TRACKING_GT_DIR / sequence)

        raw_points.append(ball[["raw_x", "raw_y"]].to_numpy())
        processed_points.append(ball[["x", "y"]].to_numpy())
        gt_points.append(ball_gt_centers(gt, len(ball)))

    raw_points = np.concatenate(raw_points)
    processed_points = np.concatenate(processed_points)
    gt_points = np.concatenate(gt_points)

    rows = [
        {"method": "raw_detection", "ball_frame_rate": detection_rate(raw_points), "ball_accuracy": ball_accuracy(raw_points, gt_points)},
        {"method": "outlier_filter_interpolation", "ball_frame_rate": detection_rate(processed_points), "ball_accuracy": ball_accuracy(processed_points, gt_points)},
    ]
    return pd.DataFrame(rows).round(4)


def related_work_template():
    rows = [
        {"method": "ByteTrack", "dataset": "SportsMOT", "HOTA": None, "MOTA": None, "IDF1": None, "source": ""},
        {"method": "OC-SORT", "dataset": "SportsMOT", "HOTA": None, "MOTA": None, "IDF1": None, "source": ""},
        {"method": "BoT-SORT", "dataset": "SoccerNet-Tracking", "HOTA": None, "MOTA": None, "IDF1": None, "source": ""},
        {"method": "ByteTrack", "dataset": "SoccerNet-Tracking", "HOTA": None, "MOTA": None, "IDF1": None, "source": ""},
    ]
    return pd.DataFrame(rows)
