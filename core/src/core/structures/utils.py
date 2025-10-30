import shlex
from pathlib import Path


def ffmpeg_command_list(video_path: Path) -> list[str]:
    return [
        "ffmpeg",
        "-i",
        str(video_path),
        "-loglevel",
        "quiet",
        "-pix_fmt",
        "bgr24",
        "-vcodec",
        "rawvideo",
        "-an",
        "-sn",
        "-f",
        "image2pipe",
        "-",
    ]


def stream_command(python_cmd: list[str], ffmpeg_cmd: list[str] | None = None) -> str:
    python = " ".join(shlex.quote(arg) for arg in python_cmd)
    if ffmpeg_cmd is None:
        return python
    ffmpeg = " ".join(ffmpeg_cmd)
    return f"{ffmpeg} | {python}"
