import shutil
from pathlib import Path

import pandas as pd
import yaml

from src import config
from src.utils import ensure_dir


def get_match_id(image_path):
    return Path(image_path).stem.split("_")[0]


def find_split(match_id):
    for split, matches in config.SPLITS.items():
        if match_id in matches:
            return split
    return None


def write_data_yaml(dataset_dir, names=None):
    dataset_dir = Path(dataset_dir)
    names = names or {index: name for index, name in enumerate(config.CLASS_NAMES)}
    data = {
        "path": str(dataset_dir),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": names,
    }
    yaml_path = dataset_dir / "data.yaml"
    with open(yaml_path, "w") as file:
        yaml.safe_dump(data, file, sort_keys=False)
    return yaml_path


def build_dataset(frames_dir=config.FRAMES_DIR, labels_dir=config.LABELS_DIR, dataset_dir=config.DATASET_DIR):
    dataset_dir = Path(dataset_dir)
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)

    for split in config.SPLITS:
        ensure_dir(dataset_dir / "images" / split)
        ensure_dir(dataset_dir / "labels" / split)

    counts = {split: 0 for split in config.SPLITS}
    skipped = 0

    for image_path in sorted(Path(frames_dir).glob("*.jpg")):
        label_path = Path(labels_dir) / f"{image_path.stem}.txt"
        split = find_split(get_match_id(image_path))

        if split is None or not label_path.exists():
            skipped += 1
            continue

        shutil.copy2(image_path, dataset_dir / "images" / split / image_path.name)
        shutil.copy2(label_path, dataset_dir / "labels" / split / label_path.name)
        counts[split] += 1

    yaml_path = write_data_yaml(dataset_dir)
    print(f"Images per split: {counts}")
    print(f"Skipped images: {skipped}")
    print(f"Dataset config: {yaml_path}")
    return counts


def count_instances(dataset_dir=config.DATASET_DIR):
    rows = []
    for split in config.SPLITS:
        counts = {name: 0 for name in config.CLASS_NAMES}
        label_files = list((Path(dataset_dir) / "labels" / split).glob("*.txt"))

        for label_path in label_files:
            for line in label_path.read_text().splitlines():
                if line.strip():
                    counts[config.CLASS_NAMES[int(line.split()[0])]] += 1

        rows.append({"split": split, "images": len(label_files), **counts})
    return pd.DataFrame(rows)
