from __future__ import annotations

import os
import logging
from pathlib import Path
from datetime import datetime, UTC
from functools import cached_property
from typing import Any, ClassVar, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, computed_field

from core.structures.utils import ffmpeg_command_list, stream_command
from core.structures.models import RaceModel, RaceResultModel, ResultModel
from core.structures.modes import TriggerMode, RunMode

from core.managers.model_manager import ModelManager

from core.utils import (
    load_config_yaml,
    encode_model_names,
    get_video_info,
)


class RaceConf(BaseModel):
    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        # Enable performance optimizations
        validate_assignment=False,  # Skip validation on assignment for performance
        extra="forbid",  # Prevent accidental attribute creation
    )

    # Class-level constants for better performance
    _DEFAULT_FPS: ClassVar[int] = 25
    _DEFAULT_SKIP_FRAME: ClassVar[int] = 1000
    _DEFAULT_FRAME_INTERVAL: ClassVar[int] = 5
    _DEFAULT_SERVER_INDEX: ClassVar[int] = 0
    _DEFAULT_GPU_INDEX: ClassVar[int] = -999

    race: RaceModel

    # Use slots-like behavior by being explicit about fields
    dt: str = Field(default_factory=lambda: datetime.now(UTC).strftime("%Y%m%d"))
    triggers: list[str] = Field(default_factory=list)
    general_model_names: list[str] = Field(default_factory=list)
    track_model_names: dict[str, list[str]] = Field(default_factory=dict)

    # mode params with better defaults
    is_debug: bool = False
    is_production: bool = False
    only_extraction: bool = False

    # Visualization params
    vis: bool = False
    save_vis: bool = False
    vis_frame: int = 2000
    vis_last_second: int = 20

    # Save params
    save_grid: bool = False
    save_plot: bool = True
    save_result: bool = True
    save_extraction: bool = False

    # Performance params
    fps: int = Field(default=_DEFAULT_FPS)
    skip_frame: int = Field(default=_DEFAULT_SKIP_FRAME)
    frame_interval: int = Field(default=_DEFAULT_FRAME_INTERVAL)

    # Simulation params
    total_frame: int = -1
    vid_len: int | None = None
    vid_fps: int | None = None
    video_path: Path | None = None
    extraction_path: Path | None = None
    root_path: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parent.parent, exclude=True
    )
    output_path: Path = Field(default_factory=lambda: Path.cwd() / "results")

    # Server and GPU
    server_index: int = Field(default=_DEFAULT_SERVER_INDEX)
    gpu_index: int = Field(default=_DEFAULT_GPU_INDEX)

    # Exclude from serialization
    run_mode: RunMode = Field(default=RunMode.FORCE_LIVE, exclude=True)
    trigger_mode: TriggerMode = Field(default=TriggerMode.NORMAL, exclude=True)
    # extracted_df: dict[str, pd.DataFrame] = Field(default_factory=dict, exclude=True)
    logger: logging.Logger = Field(
        default_factory=lambda: logging.getLogger("RaceConf"), exclude=True
    )
    model_manager: ModelManager | None = Field(default=None, exclude=True)

    def signal_file(
        self, type_: Literal["nh", "imminent"], dt: str | None = None
    ) -> Path:
        """Generate signal file path with optimized string formatting."""
        dt = dt or self.dt  # Reuse cached dt if available
        return Path(f"/tmp/{dt}-{self.race.program}-{self.race.raceno}-{type_}")

    @cached_property
    def is_vis_on(self) -> bool:
        return self.vis or self.save_vis

    @cached_property
    def all_extracted(self) -> bool:
        """Cache the extraction status check."""
        return self.model_manager.is_all_extracted

    @computed_field  # Use computed_field for dynamic properties
    @cached_property
    def is_live_gpu(self) -> bool:
        """Decide whether to run GPU live mode or use extracted data."""
        return self.run_mode.is_live

    @computed_field
    @cached_property
    def should_save_extraction(self) -> bool:
        return self.save_extraction and self.is_live_gpu and not self.is_production

    @cached_property
    def extracted_model_names(self) -> set[str]:
        return {name for name, df in self.extracted_df.items() if not df.empty}

    @cached_property
    def model_names(self) -> list[str]:
        """Cache model names computation."""
        all_model_names = self.general_model_names.copy()

        if not self.track_model_names:
            return all_model_names

        # Use match-case for cleaner logic (Python 3.10+)
        for model_type, model_names in self.track_model_names.items():
            if model_name := ModelManager.filter_track_model(
                track=self.race.track, model_names=model_names
            ):
                all_model_names.append(model_name)

        return all_model_names

    @cached_property
    def plot_path(self) -> Path:
        """Path for saving plots."""
        path = self.output_path / "plots"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @cached_property
    def graph_path(self) -> Path:
        """Path for saving graphs."""
        path = self.output_path / "graphs"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @cached_property
    def stream_path(self) -> Path:
        """Path for saving streams."""
        path = self.output_path / "streams"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @cached_property
    def is_video_exist(self) -> bool:
        """Cache video existence check."""
        return bool(self.video_path and self.video_path.exists())

    @classmethod
    def _load_and_merge_configs(
        cls, race_type: str, project_root_path: Path
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Optimized config loading with caching."""

        # Use a simple LRU cache at class level for config files
        based_config_dict = load_config_yaml(path=project_root_path)
        race_config_dict = load_config_yaml(path=project_root_path / race_type)

        return based_config_dict, race_config_dict

    @classmethod
    def based_conf(
        cls,
        race: RaceModel,
        root_path: Path,
        output_path: Path | None = None,
    ) -> RaceConf:
        """Optimized base config creation."""
        output_path = output_path or race.output_path(root_path / "results")

        based_config_dict, race_config_dict = cls._load_and_merge_configs(
            race.type, root_path
        )

        # Use dict.get with defaults for better performance
        config = cls(
            race=race,
            triggers=race_config_dict.get("trigger_types", []),
            general_model_names=race_config_dict.get("general_model_names", []),
            track_model_names=race_config_dict.get("track_model_names", {}),
            fps=based_config_dict.get("fps", cls._DEFAULT_FPS),
            skip_frame=based_config_dict.get("skip_frame", cls._DEFAULT_SKIP_FRAME),
            frame_interval=based_config_dict.get(
                "frame_interval", cls._DEFAULT_FRAME_INTERVAL
            ),
            server_index=based_config_dict.get(
                "server_index", cls._DEFAULT_SERVER_INDEX
            ),
            output_path=output_path,
            root_path=root_path,
            # logger=logger or logging.getLogger(__name__),
        )
        return config

    @classmethod
    def production_conf(
        cls,
        race: RaceModel,
        root_path: Path,
        output_path: Path | None = None,
    ) -> RaceConf:
        """Optimized production config."""
        conf = cls.based_conf(
            race=race,
            root_path=root_path,
            output_path=output_path,
        )
        conf.is_production = True
        conf.post_init()
        return conf

    @classmethod
    def simulation_conf(
        cls,
        race: RaceModel,
        root_path: Path,
        gpu_index: int = -999,
        run_mode: RunMode = RunMode.DYNAMIC_LIVE,
        only_extraction: bool = False,
        save_plot: bool = False,
        save_grid: bool = False,
        save_result: bool = False,
        save_extraction: bool = False,
        vis: bool = False,
        save_vis: bool = False,
        vis_frame: bool = False,
        vis_last_second: bool = False,
        output_path: Path | None = None,
        video_path: Path | None = None,
        extraction_path: Path | None = None,
        # logger: logging.Logger | None = None,
    ) -> RaceConf:
        conf = cls.based_conf(
            race=race,
            output_path=output_path,
            root_path=root_path,
            # logger=logger or logging.getLogger(__name__),
        )
        conf.gpu_index = gpu_index
        conf.run_mode = run_mode
        conf.only_extraction = only_extraction
        conf.save_plot = save_plot
        conf.save_grid = save_grid
        conf.save_result = save_result
        conf.save_extraction = save_extraction
        conf.vis = vis
        conf.save_vis = save_vis
        conf.vis_frame = vis_frame
        conf.vis_last_second = vis_last_second
        conf.video_path = video_path or race.video_path()
        conf.extraction_path = extraction_path or race.extraction_path()
        conf.is_production = False
        conf.post_init()
        return conf

    @classmethod
    def generate_conf(
        cls,
        race: RaceModel,
        run_mode: RunMode = RunMode.DYNAMIC_LIVE,
        **kwargs,
    ) -> RaceConf:
        """
        Alternative version using **kwargs for more flexibility
        Automatically handles None values by using class defaults
        """

        # Build final kwargs, resolving None values
        final_kwargs = {
            "race": race,
            "run_mode": run_mode,
            "is_production": False,
        }

        # Process all provided kwargs
        for key, value in kwargs.items():
            final_kwargs[key] = value

        # Create the config
        conf = cls(**final_kwargs)
        conf.post_init(load_model=False, load_video_data=False)
        return conf

    def post_init(self, load_model: bool = True, load_video_data: bool = True) -> None:
        """Optimized post-initialization."""

        if self.is_production:
            self.run_mode = RunMode.FORCE_LIVE

        if self.only_extraction:
            # Batch update for better performance
            self.save_result = False
            self.save_extraction = True
            self.logger.info(
                f"only_extraction: {self.only_extraction} | save_extraction are set to True | save_result is set to False"
            )
            if not self.run_mode.is_live:
                self.logger.info(
                    f"only_extraction: {self.only_extraction} | run_mode: {str(self.run_mode)} is set to dynamic_live"
                )
                self.run_mode = RunMode.DYNAMIC_LIVE

        if self.run_mode.EXTRACTED_ONLY:
            self.save_grid = False
            self.save_plot = False
            self.save_vis = False
            self.logger.warning(
                f"run_mode: {self.run_mode} | save_grid, save_plot, save_vis is set to False"
            )

        self.set_model_manager(load_model=load_model)
        self.set_video_data(load_video_data=load_video_data)

    def get_model_name(self, keywords: list[str]) -> str | None:
        """Optimized model name search."""
        if not keywords:
            return None

        model_names = self.model_names  # Use cached property

        # Use any() with generator for early termination
        return next(
            (
                model
                for model in model_names
                if any(keyword in model for keyword in keywords)
            ),
            None,
        )

    def set_nh(self, frame_index: int | None = None):
        """Update the nh based on signal files

        Args:
            frame_index (int | None): the index of the frame to update.
        """
        old_nh = self.race.nh

        if self.is_production:
            nh_path = str(self.signal_file("nh"))

            if os.path.isfile(nh_path):
                self.race.nh = int(open(nh_path).read())
            else:
                if self.race.nh < 5:
                    self.race.nh = 10

        if frame_index is not None:
            self.logger.info(f"NH changed: {old_nh} -> {self.race.nh}")

    def set_normal_mode(self):
        self.trigger_mode = TriggerMode.NORMAL

    def set_high_mode(self):
        self.trigger_mode = TriggerMode.HIGH

    def set_extreme_mode(self):
        self.trigger_mode = TriggerMode.EXTREME

    def is_eager(self):
        return (
            self.trigger_mode == TriggerMode.EXTREME
            or self.trigger_mode == TriggerMode.HIGH
        )

    def set_video_data(self, load_video_data: bool = True) -> bool:
        """Optimized video data setting."""
        if self.is_production:
            return True

        if not self.is_video_exist:
            return True

        if not load_video_data:
            return True

        if self.is_video_exist:
            self.vid_fps, self.total_frame, self.vid_len = get_video_info(
                self.video_path
            )

            # Optimize frame calculation
            if self.total_frame > 0 and self.vis_last_second > 0 and self.vid_fps:
                self.vis_frame = max(
                    0, int(self.total_frame - (self.vis_last_second * self.vid_fps))
                )
            return True

        self.logger.warning(
            f"[{self.race.raceid}] video data not found, skipping video data setting."
        )
        return False

    def set_model_manager(self, load_model: bool = True) -> None:
        self.model_manager = ModelManager(
            type=self.race.type,
            raceid=self.race.raceid,
            model_names=self.model_names,
            extraction_path=self.extraction_path,
            model_root_path=self.root_path / "models",
            load_model=load_model,
            run_mode=self.run_mode,
            save_grid=self.save_grid,
            gpu_index=self.gpu_index,
        )
        if load_model:
            self.run_mode = self.model_manager.run_mode

    def set_extracted_df(self):
        if self.is_live_gpu:
            self.logger.warning("Running live simulation, no extracted data required")
            return
        for name, path in self.model_extraction_path_dict.items():
            try:
                self.extracted_df[name] = pd.read_csv(path)
                self.logger.info(f"Loaded extracted data for model: {name}")
            except Exception as e:
                self.logger.error(f"Failed to load extracted data for {name}: {e}")

    def ffmpeg_cmd(self) -> list[str]:
        return ffmpeg_command_list(self.video_path)

    def python_cmd(self) -> list[str]:
        return self.race.python_command_list(
            root_path=self.root_path,
            video_path=self.video_path,
            gpu_index=self.gpu_index,
            run_mode=int(self.run_mode),
            is_production=self.is_production,
            only_extraction=self.only_extraction,
            save_plot=self.save_plot,
            save_grid=self.save_grid,
            save_result=self.save_result,
            save_extraction=self.save_extraction,
            vis=self.vis,
            save_vis=self.save_vis,
            vis_last_second=self.vis_last_second,
            vis_frame=self.vis_frame,
        )

    def stream_command(self) -> str:
        return stream_command(
            python_cmd=self.python_cmd(),
            ffmpeg_cmd=self.ffmpeg_cmd() if self.run_mode.is_streamed else None,
        )

    def to_race_result_model(self) -> RaceResultModel:
        """Optimized model flattening."""
        kwargs = self.race.model_dump()
        config_dict = self.model_dump()
        config_dict["models"] = encode_model_names(self.model_names)
        self.logger.debug(kwargs)
        self.logger.debug(config_dict)
        keep_keys = ["is_production", "server_index", "models"]
        filtered_args = {k: config_dict[k] for k in keep_keys}
        if not self.is_production:
            keep_keys.extend(["fps", "frame", "video_length"])
            filtered_args["fps"] = self.vid_fps
            filtered_args["video_length"] = self.vid_len
            filtered_args["frame"] = self.total_frame

        result = ResultModel(**filtered_args)
        return RaceResultModel(race=self.race, result=result)
