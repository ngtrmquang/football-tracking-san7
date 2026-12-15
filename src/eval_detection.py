import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from ultralytics import YOLO

from src import config
from src.utils import ensure_dir

PROJECT_TO_COCO = {
    config.PLAYER: config.COCO_PERSON,
    config.GOALKEEPER: config.COCO_PERSON,
    config.REFEREE: config.COCO_PERSON,
    config.BALL: config.COCO_BALL,
}


def build_coco_test_set(coco_names, dataset_dir=config.LOCAL_DATASET_DIR, output_dir=config.LOCAL_WORK_DIR / "coco_test"):
    dataset_dir, output_dir = Path(dataset_dir), Path(output_dir)
    if output_dir.exists():
        shutil.rmtree(output_dir)

    shutil.copytree(dataset_dir / "images" / "test", output_dir / "images" / "test")
    ensure_dir(output_dir / "labels" / "test")

    for label_path in (dataset_dir / "labels" / "test").glob("*.txt"):
        lines = []
        for line in label_path.read_text().splitlines():
            if not line.strip():
                continue
            class_id, *box = line.split()
            lines.append(" ".join([str(PROJECT_TO_COCO[int(class_id)]), *box]))
        (output_dir / "labels" / "test" / label_path.name).write_text("\n".join(lines))

    data = {
        "path": str(output_dir),
        "train": "images/test",
        "val": "images/test",
        "test": "images/test",
        "names": dict(coco_names),
    }
    yaml_path = output_dir / "data.yaml"
    with open(yaml_path, "w") as file:
        yaml.safe_dump(data, file, sort_keys=False)
    return yaml_path


def metrics_to_row(name, imgsz, metrics, player_class, ball_class):
    class_ids = [int(index) for index in metrics.box.ap_class_index]
    ap50 = dict(zip(class_ids, np.asarray(metrics.box.ap50).tolist()))
    total_ms = sum(metrics.speed.values())
    return {
        "model": name,
        "imgsz": imgsz,
        "mAP50": round(metrics.box.map50, 4),
        "mAP50-95": round(metrics.box.map, 4),
        "AP50_player": round(ap50.get(player_class, 0.0), 4),
        "AP50_ball": round(ap50.get(ball_class, 0.0), 4),
        "FPS": round(1000 / total_ms, 1) if total_ms else 0.0,
    }


def evaluate_model(name, weights, data_yaml, imgsz, player_class, ball_class):
    model = YOLO(str(weights))
    metrics = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=imgsz,
        batch=8,
        plots=False,
        project=str(config.LOCAL_WORK_DIR / "val"),
        name=name,
        exist_ok=True,
        verbose=False,
    )
    return metrics_to_row(name, imgsz, metrics, player_class, ball_class)


def run_detection_benchmark(experiments, data_yaml):
    rows = []
    for experiment in experiments:
        if experiment["type"] == "coco":
            coco_names = YOLO(experiment["weights"]).names
            coco_yaml = build_coco_test_set(coco_names)
            row = evaluate_model(experiment["name"], experiment["weights"], coco_yaml, experiment["imgsz"], config.COCO_PERSON, config.COCO_BALL)
        else:
            row = evaluate_model(experiment["name"], experiment["weights"], data_yaml, experiment["imgsz"], config.PLAYER, config.BALL)
        rows.append(row)
    return pd.DataFrame(rows)
