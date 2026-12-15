import subprocess
from pathlib import Path

from src.utils import ensure_dir


def download_video(url, output_path):
    ensure_dir(Path(output_path).parent)
    command = [
        "yt-dlp",
        "-f", "bestvideo[height<=1080][ext=mp4]",
        "-o", str(output_path),
        url,
    ]
    subprocess.run(command, check=True)
    return Path(output_path)


def cut_clip(video_path, start, end, output_path, reencode=False):
    ensure_dir(Path(output_path).parent)
    codec = ["-c:v", "libx264", "-crf", "18", "-an"] if reencode else ["-c", "copy"]
    command = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-ss", start, "-to", end,
        "-i", str(video_path),
        *codec,
        str(output_path),
    ]
    subprocess.run(command, check=True)
    return Path(output_path)


def cut_clips(video_path, segments, output_dir, match_id, reencode=False):
    clips = []
    for index, (start, end) in enumerate(segments, start=1):
        output_path = Path(output_dir) / f"{match_id}_clip{index:02d}.mp4"
        clips.append(cut_clip(video_path, start, end, output_path, reencode))
    return clips
