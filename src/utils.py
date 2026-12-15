import json
import subprocess
from pathlib import Path

import cv2
import matplotlib.pyplot as plt


def ensure_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_video_info(video_path):
    capture = cv2.VideoCapture(str(video_path))
    info = {
        "fps": capture.get(cv2.CAP_PROP_FPS) or 30.0,
        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "total_frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    capture.release()
    return info


def read_frames(video_path):
    capture = cv2.VideoCapture(str(video_path))
    while True:
        success, frame = capture.read()
        if not success:
            break
        yield frame
    capture.release()


def read_frame(video_path, frame_index=0):
    capture = cv2.VideoCapture(str(video_path))
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    success, frame = capture.read()
    capture.release()
    if not success:
        raise ValueError(f"Cannot read frame {frame_index} from {video_path}")
    return frame


def create_video_writer(output_path, fps, width, height):
    ensure_dir(Path(output_path).parent)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))


def convert_to_h264(input_path, output_path):
    command = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(input_path),
        "-vcodec", "libx264", "-pix_fmt", "yuv420p",
        str(output_path),
    ]
    subprocess.run(command, check=True)
    return Path(output_path)


def load_json(path):
    with open(path) as file:
        return json.load(file)


def save_json(path, data):
    ensure_dir(Path(path).parent)
    with open(path, "w") as file:
        json.dump(data, file, indent=2)


def show_image(image, title=None, size=(16, 9), grid_step=None):
    plt.figure(figsize=size)
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    if grid_step:
        height, width = image.shape[:2]
        plt.xticks(range(0, width, grid_step))
        plt.yticks(range(0, height, grid_step))
        plt.grid(color="yellow", alpha=0.4)
    else:
        plt.axis("off")
    if title:
        plt.title(title)
    plt.show()
