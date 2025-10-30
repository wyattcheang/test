import os
import re
import cv2
import yaml
import json
import glob
import shlex
import shutil
import logging
import moviepy
import subprocess
import numpy as np
import pandas as pd
from typing import Any
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv
from urllib.parse import parse_qsl
from collections import defaultdict
from pandas.errors import EmptyDataError

load_dotenv()


class FramePrefixFilter(logging.Filter):
    def __init__(self, frame_getter):
        super().__init__()
        self.frame_getter = frame_getter

    def filter(self, record: logging.LogRecord) -> bool:
        # Inject frame_prefix into the log record dynamically
        try:
            record.frame_prefix = self.frame_getter()
        except Exception:
            record.frame_prefix = "-"
        return True


class SafeFrameFormatter(logging.Formatter):
    def __init__(self, fmt=None, datefmt=None, frame_getter=None):
        super().__init__(fmt, datefmt)
        self.frame_getter = frame_getter

    def format(self, record):
        # Ensure frame_prefix exists in record
        if not hasattr(record, "frame_prefix"):
            if self.frame_getter is not None:
                record.frame_prefix = self.frame_getter()
            else:
                record.frame_prefix = "-"  # fallback when not provided
        return super().format(record)


class FramePrefixFormatter(logging.Formatter):
    def __init__(self, fmt=None, datefmt=None, style="%", frame_getter=None):
        super().__init__(fmt, datefmt, style)
        self.frame_getter = frame_getter

    def format(self, record):
        # Inject custom attribute into the record before formatting
        record.frame_prefix = (
            f"FRAME: {self.frame_getter()}" if self.frame_getter else "frame: ?"
        )
        return super().format(record)


def get_logger(path: str | Path, raceid: str | int, is_production: bool = False):
    filename = Path(path) / f"{raceid}.log"
    logger = logging.getLogger("ROOT")

    if logger.hasHandlers():
        logger.handlers.clear()

    logger.setLevel(logging.DEBUG if is_production else logging.INFO)

    fmt = "%(asctime)s - %(levelname)s - %(name)s - FRAME: %(frame_prefix)s %(message)s"

    formatter = SafeFrameFormatter(fmt)

    # Console handler
    stdout_handler = logging.StreamHandler()
    stdout_handler.setLevel(logging.INFO)
    stdout_handler.setFormatter(formatter)
    logger.addHandler(stdout_handler)

    # File handler
    file_handler = logging.FileHandler(filename)
    file_handler.setLevel(logging.DEBUG if is_production else logging.INFO)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


def validate_file_path(
    path: str | Path | None, valid_suffixes: str | list[str]
) -> Path | None:
    """Validate path exists, is file, and has one of the valid suffixes."""
    if not path:
        return None

    p = Path(path)
    if not (p.exists() and p.is_file()):
        return None

    # Handle both single suffix and list of suffixes
    suffixes = [valid_suffixes] if isinstance(valid_suffixes, str) else valid_suffixes
    return p if p.suffix.lower() in [s.lower() for s in suffixes] else None


def load_config_yaml(
    path: Path | str, filename: str = "config", allow_template: bool = True
) -> dict[str | int, Any]:
    """
    Load configuration from a YAML file. Falls back to `{filename}_template.yaml`
    if missing and `allow_template=True`.

    Args:
        path (Path | str): Directory where config files live.
        filename (str): Base name of the config file (default: "config").
        allow_template (bool): If True, copy from template if missing. default to True

    Returns:
        dict[str, Any]: The loaded configuration.
    """
    path = Path(path)
    config_path = path / f"{filename}.yaml"
    if not config_path.exists():
        if allow_template:
            template = path / f"{filename}_template.yaml"
            if template.exists():
                shutil.copy(template, config_path)
                print(f"Created missing config from template: {config_path}")
            else:
                raise FileNotFoundError(f"Template config is missing: {template}")
        else:
            raise FileNotFoundError(f"Config not found: {config_path}")

    with open(config_path, "r") as f:
        data = yaml.safe_load(f) or {}
        if not isinstance(data, dict):
            raise ValueError(
                f"Config file {config_path} must contain a mapping at the top level"
            )
        return data


def encode_model_names(model_names) -> str:
    """Join model names with underscores and sort them.

    Args:
        model_names ([str]): List of model names.

    Returns:
        str: Encoded model names joined by `@` with their `<MODEL_TYPE>_<MODEL_VERSION>`.
    """
    return "@".join(["_".join(name.split("_")[-2:]) for name in sorted(model_names)])


def list_files(
    dir: str | Path,
    ext: str | None = None,
    *,
    filename: str | None = None,
    starts_with: str | None = None,
    ends_with: str | None = None,
    contains: str | None = None,
    regex: str | None = None,
    recursive: bool = False,
) -> list[Path]:
    dir = Path(dir)
    if not dir.is_dir():
        return []

    pattern = "**/*" if recursive else "*"
    if ext:
        pattern += f".{ext}"

    all_files = dir.glob(pattern)

    filtered = []
    for f in all_files:
        base = f.name
        if filename and base != filename:
            continue
        if starts_with and not base.startswith(starts_with):
            continue
        if ends_with and not base.endswith(ends_with):
            continue
        if contains and contains not in base:
            continue
        if regex and not re.search(regex, base):
            continue
        filtered.append(f)

    return filtered


def read_csvs(
    dir: str | Path,
    *,
    filename: str | None = None,
    starts_with: str | None = None,
    ends_with: str | None = None,
    contains: str | None = None,
    regex: str | None = None,
    recursive: bool = False,
) -> pd.DataFrame:
    """
    Read and concatenate multiple CSV files from a directory into a single DataFrame.

    Args:
        dir (str): Path to the directory containing CSV files.
        filename (str, optional): Exact CSV filename to match.
        starts_with (str, optional): Only include CSVs starting with this prefix.
        ends_with (str, optional): Only include CSVs ending with this suffix.
        contains (str, optional): Only include CSVs containing this substring.
        regex (str, optional): Regular expression to filter filenames.
        recursive (bool, optional): Whether to search subdirectories.

    Returns:
        pd.DataFrame: Combined DataFrame of all matched CSV files. Empty if none matched.
    """
    dir = Path(dir)
    csvs = list_files(
        dir=dir,
        ext="csv",
        filename=filename,
        starts_with=starts_with,
        ends_with=ends_with,
        contains=contains,
        regex=regex,
        recursive=recursive,
    )
    df_list = []
    for file in csvs:
        try:
            if file.stat().st_size > 0:
                df = pd.read_csv(file)
                df_list.append(df)
            else:
                print(f"Skipped empty file: {file}")
        except EmptyDataError:
            print(f"Skipped unreadable or empty file: {file}")
        except Exception as e:
            print(f"Failed to read {file}: {e}")

    return pd.concat(df_list, ignore_index=True) if df_list else pd.DataFrame()


def get_filenames(
    dir: str | Path,
    ext: str = None,
    full_path: bool = False,
    *,
    starts_with: str = None,
    ends_with: str = None,
    contains: str = None,
) -> list[str] | list[Path]:
    """
    Retrieve filenames in a directory matching extension and optional filters.

    Args:
        dir (str): Path to the directory to search.
        ext (str, optional): File extension to filter by (e.g., 'csv', 'mp4').
        full_path (bool): If True, return full file paths. If False, return names without extension.
        starts_with (str, optional): Only include files starting with this prefix.
        ends_with (str, optional): Only include files ending with this suffix.
        contains (str, optional): Only include files containing this substring.

    Returns:
        list[str]: List of matching filenames or paths.
    """
    files = list_files(
        dir=dir,
        ext=ext,
        starts_with=starts_with,
        ends_with=ends_with,
        contains=contains,
    )
    if full_path:
        return files
    else:
        return [Path(file).stem for file in files]


def get_extracted_races(
    dir: str | Path, model_name: str, full_path: bool = False
) -> list[str]:
    """
    Retrieve extracted race IDs (filenames) for a specific model.

    Args:
        dir (str): Root directory containing model folders.
        model_name (str): Name of the model folder to look inside.
        full_path (bool): If True, return full file paths. Otherwise, return just race IDs.

    Returns:
        list[str]: List of race IDs or full paths for extracted CSVs under the given model.
    """
    path = Path(dir) / model_name
    return get_filenames(path, ext="csv", full_path=full_path)


def set_up_logging(path: str | Path, filename: str) -> logging.Logger:
    """Set up the logging configuration."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    handler = logging.FileHandler(path / f"{filename}.log")
    handler.setFormatter(formatter)
    logger.addHandler(handler)

    stream_handler = logging.StreamHandler()
    logger.addHandler(stream_handler)
    return logger


def parse_course_distance(
    arg: str, logger: logging.Logger | None = None
) -> tuple[int, int]:
    """
    Parse course type and distance type from a formatted argument string.

    Args:
        arg (str): A query string containing course type and distance type.
        logger (logging.Logger, optional): Logger for logging parsing failures.
    Returns:
        tuple: A tuple of two integers (course, distance).
               Returns (-999, -999) if parsing fails.
    """
    try:
        info = dict(parse_qsl(arg))
        course = int(info.get("course", -999))
        distance = int(info.get("distance", -999))
        return course, distance
    except Exception as e:
        if logger:
            logger.info(f"course_dist_info_failed = {arg}: {e}")
        return -999, -999


def get_video_data(video_path: str) -> tuple[int, int, float]:
    """Get video data such as fps, total frames, and duration.

    Args:
        video_path (str): Path to the video file.

    Returns:
        fps (int): Frames per second of the video.
        total_frames (int): Total number of frames in the video.
        duration (float): Duration of the video in seconds.
    """
    try:
        video = moviepy.VideoFileClip(video_path)
        duration = video.duration
        video_fps = video.fps
        total_frames = int(duration * video_fps)
        video.close()
        return video_fps, total_frames, duration
    except Exception as e:
        print(f"Error reading video data from {video_path}: {e}")
        return 0, 0, 0.0


def get_video_info(video_path: str | Path) -> tuple[float, int, float]:
    try:
        with moviepy.VideoFileClip(video_path) as clip:
            fps = clip.fps
            duration = clip.duration  # seconds
            total_frames = int(fps * duration)
            return fps, total_frames, duration
    except OSError as e:
        print(f"[ERROR] Cannot open video file: {video_path}\nReason: {e}")
    except Exception as e:
        print(f"[ERROR] Failed to process video: {video_path}\nReason: {e}")

    return 0.0, 0, 0.0  # fallback values on error


def is_video_ffprobe_valid(path: str):
    """Check if the video file is valid using ffprobe.

    Args:
        path (str): Path to the video file.

    Returns:
        bool: True if the video is valid, False otherwise.
    """
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        return result.returncode == 0 and result.stdout
    except Exception as e:
        print(f"Error checking video file {path}: {e}")
        return False


def is_valid_video_ffprobe(path):
    try:
        output = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                path,
            ],
            stderr=subprocess.DEVNULL,
        )
        return bool(output.strip())  # has codec
    except subprocess.CalledProcessError:
        return False


def get_priority_list_df(
    race_type: str,
    start_date: int | None = None,
    end_date: int | None = None,
    drop_duplicates: bool = True,
    frame_threshold: int = 2000,
) -> pd.DataFrame:
    """

    Read and optionally filter priority list CSVs from a directory into a single DataFrame.

    Args:
        race_type (str): The type of the race (e.g., 'FRV', 'FRA').
        start_date (int): The start date of the race in %Y%m%d.
        end_date (int): The end date of the race in %Y%m%d.
        drop_duplicates (bool): Whether to drop duplicates.
        frame_threshold (int, optional): Minimum number of frames required to keep a row when filtering. Default is 2000.

    Returns:
        pd.DataFrame: Combined and optionally filtered DataFrame of all priority list CSVs.
    """
    start_date = safe_parse_date(start_date, datetime(1990, 1, 1))
    end_date = safe_parse_date(end_date, datetime.today())
    priority_list_dir = Path(os.getenv("PRIORITY_LIST_PATH")) / race_type
    if priority_list_dir.exists():
        if not os.access(priority_list_dir, os.R_OK):
            print(f"{priority_list_dir} exists but no read access.")
            return pd.DataFrame()
    else:
        print(f"{priority_list_dir} does not exist.")
        return pd.DataFrame()
    df = read_csvs(dir=priority_list_dir, recursive=True)
    df = df[df["uraceid"].notna()].copy()
    df["raceid"] = df["uraceid"].astype(int)
    df = df[df["num_frames"].fillna(0) >= frame_threshold]
    if drop_duplicates:
        df = (
            df.assign(na_count=df.isna().sum(axis=1))  # Count NaNs per row
            .sort_values(
                ["raceid", "na_count"], ascending=[True, True]
            )  # Sort by raceid, then fewer NaNs
            .drop_duplicates(subset=["raceid"], keep="first")  # Keep best row
            .drop(columns="na_count")  # Remove helper column
            .reset_index(drop=True)  # Optional: clean index
        )

    # Extract date from raceid
    df["race_date"] = pd.Series(df["raceid"].astype(str).str[:8]).astype(int)

    # Convert JSON string to dict
    def safe_parse(x):
        if isinstance(x, str):
            try:
                return json.loads(x)
            except json.JSONDecodeError:
                return {}
        return x if isinstance(x, dict) else {}

    df["extras_auto"] = df["extras_auto"].apply(safe_parse)

    # Extract keys safely
    df["course"] = df["extras_auto"].apply(lambda x: x.get("course", -999))
    df["distance"] = df["extras_auto"].apply(lambda x: x.get("distance", -999))
    # Filter rows within start_date and end_date
    df = df[(df["race_date"] >= start_date) & (df["race_date"] <= end_date)].copy()
    df = normalized_df(df)

    return df


def normalized_df(df: pd.DataFrame):
    try:
        df = df.copy()
        df["track"] = pd.Series(df["raceid"].astype(str).str[8:11]).astype(int)
        df["width"] = df["width"].fillna(640).astype(int)
        df["height"] = df["height"].fillna(480).astype(int)
        return df
    except Exception as e:
        print(f"Error normalizing df: {e}")
        return pd.DataFrame()


def get_races_video_path(race_type: str, raceids: list[str] | None = None) -> list[str]:
    """
    Get paths to race video files.

    Args:
        race_type (str): The type/category of the race (e.g., 'FRV', 'FRA').
        raceids (list[str], optional): Specific race IDs to locate. If empty, retrieve all videos under the race type.

    Returns:
        list[str]: List of paths to video files.
    """
    video_dir = Path(os.getenv("VIDEO_PATH")) / race_type
    if raceids:
        vid_paths = [
            (video_dir / str(raceid)[8:11] / f"{raceid}.mp4").as_posix()
            for raceid in raceids
        ]
    else:
        vid_paths = glob.glob(str(video_dir / "[0-9]*" / "*.mp4"), recursive=True)
    return vid_paths


def get_manual_data(race_type: str, track: str, raceid: str) -> float:
    """Get manual data from a CSV file.
    Args:
        race_type (str): Type of the races (e.g. 'FRV', 'FRA').
        track (str): Track ID (e.g. '001').
        raceid (str): Race ID (e.g. '2023010100101').

    Returns:
        float: Manual data value if found, -1 if not found, -2 if an error occurs.
    """
    try:
        priority_list_dir = (
            Path(os.getenv("PRIORITY_LIST_PATH")) / race_type / f"{track}priority.csv"
        )
        df = pd.read_csv(priority_list_dir)
        df["uraceid"] = df["uraceid"].astype(str)
        filtered = df.loc[df["uraceid"] == raceid, "manual"]
        return filtered.iloc[0] if not filtered.empty else -1
    except Exception as e:
        print(f"Error reading manual data for {raceid}: {e}")
        return -2


def filter_videos_by_date(
    data: list[str], start_date: datetime, end_date: datetime, type: str = "path"
) -> list[str]:
    """
    Filters video paths based on whether their filenames fall within a date range.

    Args:
        data (list[str]): List of video paths.
        start_date (datetime): Start date for filtering.
        end_date (datetime): End date for filtering.
        type (str): Type of the data to filter. Can be 'path' or 'filename'. Default is 'path'.
    Returns:
        List[str]: Filtered list of video paths within the date range.
    """

    filtered_paths = []
    for path in data:
        filename = path
        if type == "path":
            filename = Path(path).name
        elif type == "raceid":
            filename = path
        try:
            file_date = datetime.strptime(filename[:8], "%Y%m%d")
            if start_date <= file_date <= end_date:
                filtered_paths.append(path)
        except ValueError:
            # Skip files that don't match the expected naming convention
            continue

    return filtered_paths


def print_dict_table(
    data: dict, title: str = "", key_title: str = "Key", value_title: str = "Value"
):
    print("\n")
    if not data:
        print("Empty dictionary.")
        return

    # Determine column widths with padding
    max_key_length = max(max(len(str(key)) for key in data), len(key_title)) + 6
    max_value_length = (
        max(max(len(str(value)) for value in data.values()), len(value_title)) + 6
    )
    total_width = max_key_length + max_value_length + 3

    # Check value types to decide alignment
    all_numeric = all(isinstance(value, (int, float)) for value in data.values())
    value_header_aligned = (
        value_title.rjust(max_value_length)
        if all_numeric
        else value_title.ljust(max_value_length)
    )

    # Print title if provided
    if title:
        print("=" * total_width)
        print(title.center(total_width))
        print("=" * total_width)

    # Print header
    print(f"{key_title.ljust(max_key_length)} | {value_header_aligned}")
    print(f"{'-' * max_key_length}-|{'-' * (max_value_length + 1)}")

    # Print rows
    for key, value in data.items():
        key_str = str(key).ljust(max_key_length)
        value_str = (
            str(value).rjust(max_value_length)
            if all_numeric
            else str(value).ljust(max_value_length)
        )
        print(f"{key_str} | {value_str}")

    print("-" * total_width)


def is_numeric_value(value: Any) -> bool:
    """Helper function to determine if a value can be treated as a number."""
    # Handle direct numeric types (int, float)
    if isinstance(value, (int, float)):
        return True

    # Handle string representations of numbers, avoiding TypeErrors
    if isinstance(value, str):
        try:
            float(value)
            return True
        except ValueError:
            return False

    return False


def format_dict_list_as_table(data: list[dict[str, Any]]) -> str:
    """
    Converts a list of dictionaries into a neatly formatted string table.
    Numeric values are right-aligned, and all other values (including headers)
    are left-aligned. Column widths are automatically determined.
    Float values are formatted to 3 decimal places.

    Args:
        data: A list of dictionaries where each dict represents a row.
              Keys are used as column headers.
    Returns:
        A string representing the data in a table format.
    """
    if not data:
        return "No data provided to format."

    def format_value(value) -> str:
        """Format value, with floats getting 3 decimal places."""
        if isinstance(value, float):
            return f"{value:.3f}"
        return str(value)

    # 1. Determine all unique headers PRESERVING ORDER
    headers = []
    seen = set()
    for d in data:
        for key in d.keys():
            if key not in seen:
                headers.append(key)
                seen.add(key)

    # Initialize widths based on header length and track column type
    col_widths: dict[str, int] = {h: len(h) for h in headers}
    col_is_numeric: dict[str, bool] = {h: True for h in headers}

    # 2. Calculate maximum width and check for numeric consistency per column
    for row_dict in data:
        for key in headers:
            value = row_dict.get(key, "")
            # Convert value to string with proper formatting
            value_str = format_value(value)
            col_widths[key] = max(col_widths[key], len(value_str))

            # Update numeric check: if any value is not numeric, the column is string-aligned
            if not is_numeric_value(value):
                col_is_numeric[key] = False

    table_lines = []

    # 3. Create the header row
    header_line_parts = []
    for h in headers:
        # Headers are always left-aligned
        header_line_parts.append(h.ljust(col_widths[h]))
    header_line = " | ".join(header_line_parts)
    table_lines.append(header_line)

    # 4. Create the separator line
    separator_parts = []
    for h in headers:
        separator_parts.append("-" * col_widths[h])
    separator_line = "-+-".join(separator_parts)
    table_lines.append(separator_line)

    # 5. Create the data rows
    for row_dict in data:
        row_parts = []
        for h in headers:
            value = row_dict.get(h, "")
            value_str = format_value(value)
            width = col_widths[h]

            if col_is_numeric[h] and value_str:
                # Right align numeric values
                row_parts.append(value_str.rjust(width))
            else:
                # Left align strings or missing values
                row_parts.append(value_str.ljust(width))

        table_lines.append(" | ".join(row_parts))

    return "\n".join(table_lines)


def format_dict_table(
    data: dict,
    title: str = "",
    key_title: str | None = None,
    value_title: str | None = None,
) -> str:
    if not data:
        return "\nEmpty dictionary."

    lines = []

    # Determine column widths with padding
    max_key_length = (
        max(max(len(str(key)) for key in data), len(key_title) if key_title else 0) + 6
    )

    max_value_length = (
        max(
            max(len(str(value)) for value in data.values()),
            len(value_title) if value_title else 0,
        )
        + 6
    )

    total_width = max_key_length + max_value_length + 3

    # Check value types to decide alignment
    all_numeric = all(isinstance(value, (int, float)) for value in data.values())

    # Prepare value header alignment safely
    if value_title:
        value_header_aligned = (
            value_title.rjust(max_value_length)
            if all_numeric
            else value_title.ljust(max_value_length)
        )
    else:
        value_header_aligned = "".ljust(max_value_length)

    # Title section
    if title:
        lines.append("=" * total_width)
        lines.append(title.center(total_width))
        lines.append("=" * total_width)

    # Header section
    if key_title and value_title:
        lines.append(f"{key_title.ljust(max_key_length)} | {value_header_aligned}")
    lines.append(f"{'-' * max_key_length}-|{'-' * (max_value_length + 1)}")

    # Data rows
    for key, value in data.items():
        key_str = str(key).ljust(max_key_length)
        if isinstance(value, Path):
            print("called")
            value_str = str(value.resolve().as_uri()).ljust(max_value_length)
        else:
            value_str = (
                str(value).rjust(max_value_length)
                if all_numeric
                else str(value).ljust(max_value_length)
            )
        lines.append(f"{key_str} | {value_str}")

    lines.append("-" * total_width)

    return "\n" + "\n".join(lines)


def list_dict_table(rows: list[dict[str, Any]]) -> str:
    """
    Return a pretty-printed table string from a list of dictionaries.

    Args:
        rows (list of dict): Each dict = one row (can have different keys).

    Returns:
        str: The formatted table as a string.
    """
    if not rows:
        return "No data."

    # --- 1. Collect all columns (union of keys across rows) ---
    columns: list[str] = []
    for r in rows:
        for k in r.keys():
            if k not in columns:
                columns.append(k)

    # --- 2. Compute max width for each column ---
    col_widths: dict[str, int] = {}
    for col in columns:
        max_val_len = max(len(str(r.get(col, ""))) for r in rows) + 2
        col_widths[col] = max(len(col), max_val_len)

    # --- 3. Build header ---
    header = " ".join(col.ljust(col_widths[col]) for col in columns)
    divider = "-" * len(header)

    # --- 4. Build rows ---
    lines = [header, divider]
    for r in rows:
        cells = []
        for col in columns:
            val = r.get(col, "")
            if isinstance(val, (int, float, bool)):  # right align numbers/bools
                cells.append(str(val).rjust(col_widths[col]))
            else:  # left align strings/other
                cells.append(str(val).ljust(col_widths[col]))
        lines.append(" ".join(cells))

    return "\n".join(lines)


def to_dict(d: defaultdict) -> dict:
    if isinstance(d, defaultdict):
        d = {k: to_dict(v) for k, v in d.items()}
    elif isinstance(d, dict):
        d = {k: to_dict(v) for k, v in d.items()}
    return d


def safe_parse_date(value: str | int | datetime | None, default: datetime) -> int:
    """Convert an arg to %Y%m%d integer format. e.g. 20250101
    Args:
        value (str, int, datetime, None): Value to convert.
        default (datetime, int, None): Default value to convert.

    Returns:
        int: Integer value to convert.
    """
    try:
        if isinstance(value, datetime):
            return int(value.strftime("%Y%m%d"))
        return int(datetime.strptime(str(value), "%Y%m%d").strftime("%Y%m%d"))
    except (ValueError, TypeError):
        print(
            f"Failed to convert value to date, defaulting to {default.strftime('%Y%m%d')}"
        )
        return int(default.strftime("%Y%m%d"))


def is_valid_date(date: int) -> bool:
    """Check if integer is a valid date in %Y%m%d format and > 0"""
    if not isinstance(date, int) or date == 0:
        return False
    try:
        datetime.strptime(str(date), "%Y%m%d")
        return True
    except ValueError:
        return False


def default_video_path(
    race_type: str, track: int | str | None = None, raceid: int | None = None
) -> Path:
    video_root_path = Path(os.getenv("VIDEO_PATH"))
    if track is None or raceid is None:
        return video_root_path / race_type
    track = str(track).zfill(3) if isinstance(track, int) else track
    return video_root_path / race_type / track / f"{raceid}.mp4"


def default_extraction_path(race_type: str):
    extraction_path = Path(os.getenv("EXTRACTION_PATH"))
    return extraction_path / race_type


def is_accessible(path: str | Path) -> tuple[bool, str]:
    """
    Check if a given path is accessible (exists and is readable).

    Args:
        path (str | Path): Path to check.

    Returns:
        bool: True if accessible, False otherwise.
    """
    p = Path(path)
    try:
        return (p.exists() and os.access(p, os.R_OK)), ""
    except Exception as e:
        return False, str(e)


def isblank(frame):
    if frame[200:300, 200:300].sum() == 0:
        return 1
    return 0


def detect_pattern(
    image: np.ndarray,
    templ: np.ndarray,
    roi: tuple[slice, slice] | None = None,
    threshold: float = 0.8,
) -> bool:
    if roi is not None:
        image = image[roi]
    result = cv2.matchTemplate(image, templ, 5)
    _, max_val, _, _ = cv2.minMaxLoc(result)
    if max_val > threshold:
        return True
    else:
        return False


def crop_black_bars(image: np.ndarray, cut_percent: float = 0.24) -> np.ndarray:
    """Crop top and bottom black bars from the image.

    Args:
        image (np.ndarray): Input image.
        cut_percent (float): Percentage to crop from top and bottom.

    Returns:
        np.ndarray: Cropped image.
    """
    height, _, _ = image.shape
    bar_height = int(height * cut_percent)
    return image[bar_height : height - bar_height, :]


def write_to_csv(info, name, header):
    name_csv = "{}.csv".format(name)
    df = pd.DataFrame(info, columns=header)
    df.to_csv(name_csv, header=True, index=False)


def safe_parse_iso_datetime(
    value: str | int | datetime | None, default: datetime | None = None
) -> datetime | None:
    """
    Parse various datetime formats and return datetime object,
    or default/None if invalid.

    Args:
        value: Can be:
            - str: ISO format, date strings, or other common formats
            - int: Unix timestamp (seconds or milliseconds)
            - datetime: Python datetime object
        default: Optional fallback datetime object if parsing fails.

    Returns:
        datetime object or:
            - default if provided
            - None if parsing fails and no default is given
    """
    if value is None:
        return default

    try:
        # Case 1: Already a datetime object
        if isinstance(value, datetime):
            return value

        # Case 2: Integer (Unix timestamp)
        elif isinstance(value, int):
            # Handle both seconds and milliseconds timestamps
            if value > 1e10:  # Milliseconds (> year 2001 in ms)
                timestamp = value / 1000
            else:  # Seconds
                timestamp = value

            # Validate reasonable timestamp range (1970-2100)
            if not (0 <= timestamp <= 4102444800):  # 2100-01-01
                return default

            return datetime.fromtimestamp(timestamp)

        # Case 3: String
        elif isinstance(value, str):
            value = value.strip()
            if not value:
                print(
                    f"[ERROR] Failed to parse datetime: {value}, defaulting to {default}"
                )
                return default

            formats_to_try = [
                "%Y-%m-%dT%H:%M:%S.%fZ",
                "%Y-%m-%dT%H:%M:%S.%f",
                "%Y-%m-%dT%H:%M:%SZ",
                "%Y-%m-%dT%H:%M:%S",
                "%Y-%m-%dT%H:%M",
                "%Y-%m-%d",
                "%Y/%m/%d",
                "%d/%m/%Y",
                "%m/%d/%Y",
                "%d-%m-%Y",
                "%m-%d-%Y",
                "%Y-%m-%d %H:%M:%S",
                "%Y-%m-%d %H:%M",
                "%d/%m/%Y %H:%M:%S",
                "%m/%d/%Y %H:%M:%S",
                "%d-%m-%Y %H:%M:%S",
                "%m-%d-%Y %H:%M:%S",
                "%Y%m%d",
                "%Y%m%d%H%M%S",
            ]

            tz_patterns = [
                (r"Z$", ""),
                (r"[+-]\d{2}:?\d{2}$", ""),
                (r"\s+UTC$", ""),
                (r"\s+GMT$", ""),
            ]

            clean_value = value
            for pattern, replacement in tz_patterns:
                clean_value = re.sub(pattern, replacement, clean_value)

            for fmt in formats_to_try:
                try:
                    return datetime.strptime(clean_value, fmt)
                except ValueError:
                    continue

            # Special cases
            if clean_value.lower() in ["now", "today"]:
                return datetime.now()

            # Try numeric string as timestamp
            try:
                timestamp = float(clean_value)
                return safe_parse_iso_datetime(int(timestamp), default=default)
            except ValueError:
                pass

            print(f"[ERROR] Failed to parse datetime: {value}, defaulting to {default}")
            return default

    except Exception as e:
        print(f"[ERROR] Failed to parse datetime: {e}, defaulting to {default}")
        return default


def stream_command(ffmpeg_cmd: list[str], python_cmd: list[str]) -> str:
    ffmpeg = " ".join(ffmpeg_cmd)
    python = " ".join(shlex.quote(arg) for arg in python_cmd)
    return f"{ffmpeg} | {python}"


def find_fr_dirs_with_config(root: str | Path) -> list[Path]:
    root = Path(root)
    print(root)
    return [
        dir
        for dir in root.glob("FR*")
        if dir.is_dir() and (dir / "config.yaml").exists()
    ]
