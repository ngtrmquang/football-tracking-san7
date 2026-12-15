import argparse
from pathlib import Path

from src import config
from src.pipeline import analyze_video, render_video, save_reports
from src.pitch_setup import load_pitch_config, pitch_config_path


def parse_args():
    parser = argparse.ArgumentParser(description="Football 7v7 tracking pipeline")
    parser.add_argument("--video", required=True)
    parser.add_argument("--weights", default=str(config.WEIGHTS_DIR / "finetune_1280_aug.pt"))
    parser.add_argument("--tracker", default="botsort", choices=config.TRACKERS)
    parser.add_argument("--pitch-config", default=None)
    parser.add_argument("--output-dir", default=str(config.OUTPUT_DIR))
    parser.add_argument("--imgsz", type=int, default=config.INFERENCE_IMGSZ)
    return parser.parse_args()


def main():
    args = parse_args()
    video_path = Path(args.video)
    output_dir = Path(args.output_dir) / video_path.stem / args.tracker

    pitch_config = load_pitch_config(args.pitch_config or pitch_config_path(video_path))

    print(f"Analyzing {video_path.name} with {args.tracker}...")
    analysis = analyze_video(video_path, args.weights, args.tracker, pitch_config, args.imgsz)

    print("Rendering video...")
    video_output = render_video(video_path, analysis, output_dir / "annotated.mp4")

    summary = save_reports(analysis, output_dir)

    print(f"Output video: {video_output}")
    print(f"Reports: {output_dir}")
    for key, value in summary.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
