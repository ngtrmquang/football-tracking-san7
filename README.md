# Football 7v7 Tracking

Detection, tracking and tactical analysis for 7-a-side football, running fully on Google Colab with data stored on Google Drive.

## Drive layout

Upload this folder to `MyDrive/football-7v7-tracking`.

```
football-7v7-tracking/
├── data/
│   ├── raw_videos/        match1.mp4, match2.mp4, ...
│   ├── clips/             match1_clip01.mp4, ...
│   ├── frames/            created by notebook 00
│   ├── labels/            YOLO labels (draft, then corrected)
│   ├── dataset_yolo/      created by notebook 00
│   ├── test_videos/       match6_clip01.mp4, ...
│   ├── tracking_gt/       match6_clip01/gt/gt.txt, labels.txt
│   └── pitch_configs/     match6_clip01.json
├── notebooks/
├── src/
├── weights/
├── runs/
├── outputs/
├── main.py
└── requirements.txt
```

## Notebooks

| Notebook | Purpose |
| --- | --- |
| `00_prepare_data.ipynb` | Cut clips, extract frames, remove blurry frames, draft labels, group split |
| `01_train_detection.ipynb` | Fine-tune YOLO11s at 640 and 1280 with augmentation |
| `02_evaluate.ipynb` | Detection, tracking, ROI and ball ablation tables |
| `03_run_pipeline.ipynb` | Pitch config and full pipeline video output |

## Naming rules

- Clips: `matchX_clipYY.mp4`
- Frames: `matchX_clipYY_0001.jpg`
- Split by match is set in `src/config.py` (`SPLITS`)
- Classes: `0 player`, `1 goalkeeper`, `2 referee`, `3 ball`
