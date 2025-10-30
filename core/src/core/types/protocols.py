import logging
import numpy as np
from typing import Protocol, Any

from .conf import RaceConf
from core.structures.models import RaceModel, TriggerModel


class StreamTextProtocol(Protocol):
    fontsize: int = 7

    @property
    def text(self) -> str | list[tuple[str, Any]]:
        return ""

    def write(self, ax, text: str | list[tuple[str, Any]] = None):
        if text is None:
            text = self.text
        if isinstance(text, str):
            text_str = text
        else:
            lines = text.items() if isinstance(text, dict) else text
            text_str = "\n".join(f"{k:<25}: {v}" for k, v in lines)
        ax.clear()
        ax.axis("off")
        ax.text(
            0.05,  # x: 5% from left edge (prevents clipping)
            0.95,  # y: 95% from bottom = near top (correct for va='top')
            text_str,
            transform=ax.transAxes,  # Use axis coordinates (0-1 range)
            fontsize=self.fontsize,
            fontfamily="monospace",
            ha="left",  # Horizontal align: left
            va="top",  # Vertical align: top (text grows downward)
            wrap=False,  # Don't auto-wrap (can cause issues with formatting)
        )


class RaceModelProtocol(Protocol):
    race: RaceModel
    logger: logging.Logger

    @property
    def type(self) -> str:
        return self.race.type

    @property
    def raceid(self) -> int:
        return self.race.raceid

    @property
    def program(self) -> str:
        return self.race.program

    @property
    def track(self) -> int:
        return self.race.track

    @property
    def track_str(self) -> str:
        return self.race.track_str

    @property
    def raceno(self) -> int:
        return self.race.raceno

    @property
    def height(self) -> int:
        return self.race.height

    @property
    def width(self) -> int:
        return self.race.width

    @property
    def frame_shape(self) -> tuple:
        return self.race.frame_shape

    @property
    def zero_frame(self) -> np.ndarray:
        return self.race.zero_frame

    @property
    def course(self) -> int:
        return self.race.course

    @property
    def distance(self) -> int:
        return self.race.distance


class TriggerProtocol(Protocol):
    race_conf: RaceConf
    trigger: TriggerModel

    @property
    def frame_index(self) -> int:
        return 0

    @property
    def raceid(self) -> int:
        return self.race_conf.race.raceid

    @property
    def track(self) -> int:
        return self.race_conf.race.track

    @property
    def fps(self) -> float:
        return self.race_conf.fps

    @property
    def frame_interval(self) -> float:
        return self.race_conf.frame_interval

    @property
    def nh(self) -> int:
        return 0

    def process(self):
        pass

    def cancel(self):
        self.trigger.reset()

    def set_trigger(
        self, property: str, frame_index: int | None = None, score: float = 0.0
    ) -> None:
        frame_index = frame_index if frame_index else self.frame_index
        if (
            self.trigger.status
            and self.trigger.property == property
            and self.trigger.frame == frame_index
        ):
            return
        self.trigger.set(property=property, frame=frame_index, score=score)
