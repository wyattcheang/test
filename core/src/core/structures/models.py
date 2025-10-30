from __future__ import annotations

import json
from enum import Enum
from typing import Any
from pathlib import Path
from datetime import datetime, date, UTC

import humps
import numpy as np

from pydantic import BaseModel, ConfigDict, Field

from .utils import ffmpeg_command_list, stream_command
from ..utils import (
    default_video_path,
    default_extraction_path,
    format_dict_list_as_table,
)

# ---- Shared constants ----
RESULTS_ROOT = Path(__file__).resolve().parent.parent / "results"


class ResultType(str, Enum):
    MISS = "MISS"
    LATE = "LATE"
    ON_TIME = "ON_TIME"
    EARLY = "EARLY"


def race_result_str(data: dict[str, Any]) -> tuple[str, int]:
    lines = ["RACE RESULT:"]
    keys_to_display = [
        "raceid",
        "type",
        "track",
        "program",
        "nh",
        "server_index",
        "frame",
        "fps",
        "video_length",
        "is_production",
        "models",
        "extra_info",
    ]

    if data.get("updated_at", None):
        keys_to_display.append("updated_at")

    key_width = max(len(k) for k in keys_to_display)
    value_width = max(len(data.get("models", "")), 60)
    width = key_width + value_width + 3

    lines.append("=" * width)

    for k in keys_to_display:
        lines.append(f"{k.ljust(key_width)} : {data.get(k, None)}")

    lines.append("=" * width)
    return "\n".join(lines), width


class CtmBaseModel(BaseModel):
    model_config = ConfigDict(
        alias_generator=humps.camelize,
        populate_by_name=True,
        from_attributes=True,
        extra="ignore",
    )

    def save_local(self, storage_dir: str | Path, prefix: str) -> Path:
        """
        Save this race instance as a JSON file inside <storage_dir>/races.

        Args:
            storage_dir: Root directory to store race files.
            prefix: The filename prefix to use.

        Returns:
            True if saved successfully, False otherwise.
        """
        storage_path = Path(storage_dir) / prefix
        storage_path.mkdir(parents=True, exist_ok=True)

        filename = f"{prefix}_{self.raceid}_{datetime.now().isoformat()}.json"
        filepath = storage_path / filename
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with filepath.open("w", encoding="utf-8") as f:
            json.dump(self.model_dump(), f, indent=2, default=str)
        return filepath


class RaceModel(CtmBaseModel):
    raceid: int
    type: str
    nh: int = -1
    program: str = "TST"
    course: int = -999
    distance: int = -999
    width: int = 640
    height: int = 480

    # ---------- Properties ----------

    @property
    def extra(self):
        return f"course={self.course}&distance={self.distance}"

    @property
    def raceno(self) -> int:
        return int(str(self.raceid)[-2:])

    @property
    def track(self) -> int:
        return int(str(self.raceid)[8:11])

    @property
    def track_str(self) -> str:
        return str(self.track).zfill(3)

    @property
    def date(self) -> date:
        date_str = str(self.raceid)[:8]
        return datetime.strptime(date_str, "%Y%m%d").date()

    @property
    def frame_shape(self) -> tuple[int, int, int]:
        return self.height, self.width, 3

    @property
    def zero_frame(self) -> np.ndarray:
        return np.zeros(self.frame_shape, np.uint8)

    # ---------- Paths ----------
    def output_path(self, result_path: Path | None = None) -> Path:
        return (result_path or RESULTS_ROOT) / self.type / self.track_str

    def stream_path(self, result_path: Path | None = None) -> Path:
        return self.output_path(result_path) / "streams" / f"{self.raceid}.mp4"

    def video_path(self, video_race_type_path: Path | None = None) -> Path:
        return (
            default_video_path(
                race_type=self.type, track=self.track, raceid=self.raceid
            )
            if video_race_type_path is None
            else video_race_type_path / self.track_str / f"{self.raceid}.mp4"
        )

    def extraction_path(self, extraction_root_path: Path | None = None) -> Path:
        return (
            default_extraction_path(race_type=self.type)
            if extraction_root_path is None
            else extraction_root_path / self.type
        )

    def upsert_race_query_data(self) -> dict[str, Any]:
        data = self.model_dump(by_alias=True)
        data["raceid"] = str(self.raceid)
        return data

    def save_local(self, storage_dir: str | Path, prefix: str = "race") -> Path:
        return super().save_local(storage_dir, prefix)

    def python_command_list(
        self,
        root_path: Path,
        video_path: Path,
        gpu_index: int = -999,
        is_production: bool = False,
        only_extraction: bool = False,
        run_mode: int = 1,
        save_plot: bool = False,
        save_grid: bool = False,
        save_result: bool = False,
        save_extraction: bool = False,
        vis: bool = False,
        save_vis: bool = False,
        vis_last_second: int = 20,
        vis_frame: int = 2000,
    ) -> list[str]:
        stream_path = root_path / self.type / "stream.py"
        cmd = [
            "python",
            str(stream_path),
            str(self.raceid),
            str(self.program),
            str(self.width),
            str(self.height),
            str(int(not is_production)),
            str(self.extra),
        ]

        if not is_production:
            cmd.append("--nh")
            cmd.append(str(self.nh))

            cmd.append("--gpu-index")
            cmd.append(str(gpu_index))

            cmd.append("--video-path")
            cmd.append(str(video_path))

            cmd.append("--mode")
            cmd.append(f"{int(run_mode)}")

            if only_extraction:
                cmd.append("--only-extraction")
            if save_plot:
                cmd.append("--save-plot")
            if save_grid:
                cmd.append("--save-grid")
            if save_result:
                cmd.append("--save-result")
            if save_extraction:
                cmd.append("--save-extraction")

            if vis:
                cmd.append("--vis")
            if save_vis:
                cmd.append("--save-vis")

            if vis or save_vis:
                if vis_last_second > 0:
                    cmd.extend(["--vis-last-second", str(vis_last_second)])
                else:
                    cmd.extend(["--vis-frame", str(vis_frame)])
        return cmd

    def stream_command(
        self,
        root_path: Path,
        video_path: Path,
        gpu_index: int = -999,
        is_production: bool = False,
        only_extraction: bool = False,
        run_mode: int = 1,
        save_plot: bool = False,
        save_grid: bool = False,
        save_result: bool = False,
        save_extraction: bool = False,
        vis: bool = False,
        save_vis: bool = False,
        vis_last_second: int = 20,
        vis_frame: int = 2000,
    ) -> str:
        ffmpeg_cmd = ffmpeg_command_list(video_path)
        python_cmd = self.python_command_list(
            root_path=root_path,
            video_path=video_path,
            gpu_index=gpu_index,
            is_production=is_production,
            only_extraction=only_extraction,
            run_mode=run_mode,
            save_plot=save_plot,
            save_grid=save_grid,
            save_result=save_result,
            save_extraction=save_extraction,
            vis=vis,
            save_vis=save_vis,
            vis_last_second=vis_last_second,
            vis_frame=vis_frame,
        )
        return stream_command(ffmpeg_cmd, python_cmd)

    def __str__(self) -> str:
        """Return a YAML-style string representation of the race configuration."""
        return (
            f"race:\n"
            f"  raceid: {self.raceid}\n"
            f"  type: {self.type}\n"
            f"  program: {self.program}\n"
            f"  nh: {self.nh}\n"
            f"  course: {self.course}\n"
            f"  distance: {self.distance}\n"
            f"  resolution:\n"
            f"    width: {self.width}\n"
            f"    height: {self.height}"
        )


class ResultModel(CtmBaseModel):
    fps: float = 25.0
    frame: int = -1
    video_length: float = 0.0
    models: str
    server_index: int = 0
    is_production: bool = False
    extra_info: dict[str, Any] = {}
    triggers: list[TriggerModel] = []
    updated_at: datetime | None = None
    created_at: datetime | None = None

    result_type: ResultType = Field(default=ResultType.MISS, exclude=True)

    @property
    def first_trigger(self) -> TriggerModel | None:
        self.sort_triggers()
        return self.triggers[0] if self.triggers else None

    def add_trigger(self, trigger: TriggerModel) -> None:
        if trigger not in self.triggers:
            self.triggers.append(trigger)
        self.update_trigger_time()
        self.sort_triggers()

    def sort_triggers(self, reverse: bool = False) -> None:
        """
        Sort triggers by frame number in-place.

        Args:
            reverse: If True, sort in descending order (largest frame first)
                    If False, sort in ascending order (smallest frame first)
        """
        self.triggers.sort(key=lambda t: t.frame, reverse=reverse)

    def set_result_type(
        self,
        on_time_threshold: tuple[float, float] = (11.6, 25),
        early_tolerance: float = 10.0,
        manual: float | None = None,
        append_manual: bool = True,
    ) -> None:
        first_trigger = self.first_trigger

        if first_trigger is None:
            self.result_type = ResultType.MISS
            return

        min_threshold, max_threshold = on_time_threshold
        if first_trigger.time < min_threshold:
            self.result_type = ResultType.LATE
            return

        if manual:
            max_threshold = early_tolerance + manual
        if first_trigger.time > max_threshold:
            self.result_type = ResultType.EARLY
            return

        self.result_type = ResultType.ON_TIME

        if manual is not None and append_manual:
            frame = self.frame - int(manual * self.fps)
            trigger = TriggerModel(type="human", property="Manual", frame=frame)
            self.add_trigger(trigger)

    def model_post_init(self, __context: Any):
        self.update_trigger_time()

    def update_trigger_time(self):
        for trigger in self.triggers:
            trigger.time = (self.frame - trigger.frame) / self.fps

    def is_missed(self, threshold: float = 11.6) -> bool:
        if not self.triggers:
            return True
        return all(trigger.time < threshold for trigger in self.triggers)

    def is_early(
        self,
        ont_time_threshold: tuple[float, float] = (11.6, 25.0),
        manual_allowance: float = 10.0,
        manual_ref: float | None = None,
    ) -> bool:
        _, max_threshold = ont_time_threshold
        if manual_ref:
            max_threshold = manual_allowance + manual_ref
        self.sort_triggers()
        if first_trigger := self.first_trigger:
            return first_trigger.time > max_threshold
        return False

    def save_local(self, storage_dir: str | Path, prefix: str = "result") -> Path:
        return super().save_local(storage_dir, prefix)

    def trigger_str(self, width: int) -> str:
        lines = ["TRIGGERS:", "-" * width]

        # ----- Dynamic Trigger Table -----
        if triggers := self.triggers:
            self.update_trigger_time()
            trigger_dict = [trigger.dump_log_dict(fps=self.fps) for trigger in triggers]
            lines.append(format_dict_list_as_table(trigger_dict))
        else:
            lines.append("(no triggers defined)")

        lines.append("=" * width)
        return "\n" + "\n".join(lines)

    def __str__(self) -> str:
        """Return a YAML-style summary of the result model."""
        created_str = self.created_at.isoformat() if self.created_at else "null"
        updated_str = self.updated_at.isoformat() if self.updated_at else "null"

        lines = [
            "result:",
            f"  result_type: {self.result_type.name}",
            f"  fps: {self.fps}",
            f"  frame: {self.frame}",
            f"  video_length: {self.video_length}",
            f"  models: {self.models}",
            f"  server_index: {self.server_index}",
            f"  is_production: {self.is_production}",
            f"  created_at: {created_str}",
            f"  updated_at: {updated_str}",
            f"  extra_info:",
        ]

        if self.extra_info:
            for k, v in self.extra_info.items():
                lines.append(f"    {k}: {v}")
        else:
            lines.append("    {}")

        # ----- Triggers -----
        lines.append(f"  triggers: ({len(self.triggers)})")
        if self.triggers:
            for t in self.triggers:
                lines.append(
                    f"    - type: {t.type}\n"
                    f"      property: {t.property}\n"
                    f"      frame: {t.frame}\n"
                    f"      time: {getattr(t, 'time', 'N/A'):.3f}"
                )
        else:
            lines.append("    - (none)")

        return "\n".join(lines)


class TriggerModel(CtmBaseModel):
    type: str
    property: str = ""
    frame: int = 0
    log_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    # Excluded fields with defaults
    time: float | None = Field(default=None, exclude=True)
    status: bool = Field(default=False, exclude=True)
    score: float = Field(default=0.0, exclude=True)

    def plot_name(self) -> str:
        return self.property.lower().replace(" ", "_")

    def save_local(self, storage_dir: str | Path, prefix: str = "trigger") -> Path:
        return super().save_local(storage_dir, prefix)

    def set(self, property: str, frame: int, score: float = 0.0):
        if not self.status:
            self.status = True
            self.property = property
            self.frame = frame
            self.score = score

    def reset(self):
        self.frame = 0
        self.property = ""
        self.status = False
        self.score = 0.0

    def set_log_at(self):
        self.log_at = datetime.now(UTC)

    def to_signal_dict(self):
        return {
            "type": "signal",
            "property": self.property,
            "frame": self.frame,
            "status": self.status,
            "score": self.score,
            "created_at": datetime.now().isoformat(),
        }

    def dump_log_dict(self, fps: float | None = None):
        log_dict = {
            "TYPE": self.type.upper(),
            "PROPERTY": self.property,
            "FRAME": self.frame,
            "TIME": self.time,
        }
        if fps:
            total_seconds = int(self.frame / fps)
            minutes, seconds = divmod(total_seconds, 60)
            log_dict["VID TIME"] = f"{minutes:02d}:{seconds:02d}"

        return log_dict

    def __str__(self) -> str:
        time_text = f" {self.time:>10.3f}" if self.time else ""
        return (
            f"{self.type.upper():<10} {self.property:<50} {self.frame:>8} {time_text}"
        )

    def __hash__(self):
        return hash((self.property, self.type))

    def __eq__(self, other):
        if not isinstance(other, TriggerModel):
            return NotImplemented
        return self.property == other.property and self.type == other.type


class RaceResultsModel(CtmBaseModel):
    race: RaceModel
    results: list[ResultModel]

    def to_race_result_model(
        self,
        server_index: int = 0,
        is_production: bool = False,
    ) -> RaceResultModel | None:
        """Finds a matching result and returns a flattened RaceResultModel."""
        result = next(
            (
                r
                for r in self.results
                if r.server_index == server_index and r.is_production == is_production
            ),
            None,
        )
        if result:
            return RaceResultModel(race=self.race, result=result)
        return None

    def save_local(self, storage_dir: str | Path, prefix: str = "race_results") -> Path:
        return super().save_local(storage_dir, prefix)


class RaceResultModel(CtmBaseModel):
    race: RaceModel
    result: ResultModel

    def to_race_model(self) -> RaceModel:
        return self.race

    def __str__(self) -> str:
        data = {
            **self.race.model_dump(),
            **self.result.model_dump(),
            "track": self.race.track,
        }
        race_result_text, width = race_result_str(data)
        trigger_text = self.result.trigger_str(width)
        return "\n" + "\n".join([race_result_text, trigger_text])

    def save_local(self, storage_dir: str | Path, prefix: str = "race_result") -> Path:
        return super().save_local(storage_dir, prefix)

    def plot_graphs(self, result_path: Path | None = None) -> list[Path]:
        base = self.race.output_path(result_path) / "plots"
        return [
            base / f"{self.race.raceid}_{t.plot_name()}_plot.png"
            for t in sorted(self.result.triggers, key=lambda t: t.time, reverse=True)
        ]

    def flatten(self) -> FlattenRaceResult:
        return FlattenRaceResult(**self.race.model_dump(), **self.result.model_dump())


class FlattenRaceResult(RaceModel, ResultModel):
    def plot_graphs(self, result_path: Path | None = None) -> list[Path]:
        base = self.output_path(result_path) / "plots"
        return [
            base / f"{self.raceid}_{t.plot_name()}_plot.png"
            for t in sorted(self.triggers, key=lambda t: t.time, reverse=True)
        ]

    def __str__(self) -> str:
        data = {**self.model_dump(), "track": self.track}
        race_result_text, width = race_result_str(data)
        trigger_text = self.trigger_str(width)
        return "\n" + "\n".join([race_result_text, trigger_text])
