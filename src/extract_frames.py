import shutil
import subprocess
from pathlib import Path

import cv2
from ultralytics import YOLO

from src import config
from src.utils import ensure_dir


def extract_frames(clip_path, output_dir, fps=config.EXTRACT_FPS):
    ensure_dir(output_dir)
    pattern = Path(output_dir) / f"{Path(clip_path).stem}_%04d.jpg"
    command = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(clip_path),
        "-vf", f"fps={fps}",
        "-q:v", "2",
        str(pattern),
    ]
    subprocess.run(command, check=True)


def extract_all_clips(clip_dir=config.CLIP_DIR, output_dir=config.FRAMES_DIR, fps=config.EXTRACT_FPS):
    clips = sorted(Path(clip_dir).glob("*.mp4"))
    for clip_path in clips:
        extract_frames(clip_path, output_dir, fps)
        print(f"Extracted: {clip_path.name}")
    total = len(list(Path(output_dir).glob("*.jpg")))
    print(f"Total frames: {total}")
    return total


def blur_score(image_path):
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def move_blurry_frames(frames_dir=config.FRAMES_DIR, rejected_dir=config.REJECTED_DIR, threshold=config.BLUR_THRESHOLD):
    ensure_dir(rejected_dir)
    moved = []
    for image_path in sorted(Path(frames_dir).glob("*.jpg")):
        if blur_score(image_path) < threshold:
            shutil.move(str(image_path), str(Path(rejected_dir) / image_path.name))
            moved.append(image_path.name)
    print(f"Moved {len(moved)} blurry frames to {rejected_dir}")
    return moved


def write_classes_file(labels_dir):
    classes_path = Path(labels_dir) / "classes.txt"
    classes_path.write_text("\n".join(config.CLASS_NAMES))


def auto_label(
    frames_dir=config.FRAMES_DIR,
    labels_dir=config.LABELS_DIR,
    model_name=config.AUTO_LABEL_MODEL,
    conf=config.AUTO_LABEL_CONF,
    imgsz=config.INFERENCE_IMGSZ,
    overwrite=False,
):
    ensure_dir(labels_dir)
    model = YOLO(model_name)
    classes = list(config.COCO_TO_PROJECT)
    results = model.predict(str(frames_dir), stream=True, conf=conf, imgsz=imgsz, classes=classes, verbose=False)

    written = 0
    for result in results:
        label_path = Path(labels_dir) / f"{Path(result.path).stem}.txt"
        if label_path.exists() and not overwrite:
            continue

        lines = []
        for coco_class, box in zip(result.boxes.cls.tolist(), result.boxes.xywhn.tolist()):
            class_id = config.COCO_TO_PROJECT[int(coco_class)]
            x, y, w, h = box
            lines.append(f"{class_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")

        label_path.write_text("\n".join(lines))
        written += 1

    write_classes_file(labels_dir)
    print(f"Draft labels written: {written}")
    return written
