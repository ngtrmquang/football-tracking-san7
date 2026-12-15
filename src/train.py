import shutil
from pathlib import Path

import albumentations as A
from ultralytics import YOLO

from src import config
from src.split_dataset import write_data_yaml
from src.utils import ensure_dir

AUGMENTATION_ARGS = {
    "fliplr": 0.5,
    "flipud": 0.0,
    "degrees": 0.0,
    "hsv_h": 0.015,
    "hsv_s": 0.5,
    "hsv_v": 0.4,
    "scale": 0.4,
    "translate": 0.1,
    "mosaic": 1.0,
    "close_mosaic": 10,
    "erasing": 0.0,
    "mixup": 0.0,
}

EXPERIMENTS = {
    "finetune_640": {"imgsz": 640, "custom_augmentation": False},
    "finetune_1280_aug": {"imgsz": 1280, "custom_augmentation": True},
}


def blur_transforms():
    return [
        A.Blur(blur_limit=5, p=0.05),
        A.MotionBlur(blur_limit=7, p=0.1),
        A.CLAHE(p=0.01),
        A.ToGray(p=0.01),
    ]


def copy_dataset_to_local(source_dir=config.DATASET_DIR, target_dir=config.LOCAL_DATASET_DIR):
    target_dir = Path(target_dir)
    if target_dir.exists():
        shutil.rmtree(target_dir)
    shutil.copytree(source_dir, target_dir)
    yaml_path = write_data_yaml(target_dir)
    print(f"Local dataset ready: {yaml_path}")
    return yaml_path


def build_train_args(name, data_yaml, epochs, batch, device):
    experiment = EXPERIMENTS[name]
    train_args = {
        "data": str(data_yaml),
        "epochs": epochs,
        "imgsz": experiment["imgsz"],
        "batch": batch,
        "device": device,
        "patience": config.PATIENCE,
        "workers": config.WORKERS,
        "project": str(config.RUNS_DIR),
        "name": name,
        "exist_ok": True,
    }
    if experiment["custom_augmentation"]:
        train_args.update(AUGMENTATION_ARGS)
        train_args["augmentations"] = blur_transforms()
    return train_args


def train_experiment(name, data_yaml, epochs=config.EPOCHS, batch=config.BATCH, device=0, resume=False):
    run_dir = config.RUNS_DIR / name
    last_checkpoint = run_dir / "weights" / "last.pt"

    if resume and last_checkpoint.exists():
        model = YOLO(str(last_checkpoint))
        model.train(resume=True)
    else:
        model = YOLO(config.BASE_MODEL)
        model.train(**build_train_args(name, data_yaml, epochs, batch, device))

    ensure_dir(config.WEIGHTS_DIR)
    target_path = config.WEIGHTS_DIR / f"{name}.pt"
    shutil.copy2(run_dir / "weights" / "best.pt", target_path)
    print(f"Best weights saved to: {target_path}")
    return target_path
