from __future__ import annotations

from functools import cached_property
from dataclasses import dataclass, field


@dataclass
class SeqModelConf:
    model_name: str
    fps: float = 25
    frame_interval: int = 5
    grid_size: int = 4
    target_size: int = 320
    crop_sq: float = 0.24
    windows: list[int] = field(default_factory=lambda: [16])
    use_draw_objs: bool = True
    _custom_gaps: list[list[int]] | None = None

    def __post_init__(self):
        custom_gaps = []

        if "DRONE" in self.model_name:
            self.grid_size = 3
            self.crop_sq = 0.18
            self.use_draw_objs = False

        elif "FRV_SEQ_UNIFORMNESS" in self.model_name:
            self.crop_sq = 0.18

        elif "FRV_SEQ_WEIGHTEDSQX" in self.model_name:
            custom_gaps = [
                [
                    -45,
                    -50,
                    -55,
                    -60,
                    -25,
                    -30,
                    -35,
                    -40,
                    -5,
                    -10,
                    -15,
                    -20,
                    -4,
                    -3,
                    -2,
                    -1,
                ]
            ]
            self.crop_sq = 0.18

        elif "FRA_SEQ" in self.model_name:
            custom_gaps = [
                [
                    -148,
                    -128,
                    -108,
                    -88,
                    -68,
                    -58,
                    -48,
                    -38,
                    -28,
                    -23,
                    -18,
                    -13,
                    -7,
                    -5,
                    -3,
                    -1,
                ]
            ]
            self.target_size = 640

        elif "FRV_SEQ" in self.model_name or "ACTIONSEQ" in self.model_name:
            for wd in self.windows:
                gap_in_frames = int(
                    self.fps * wd / self.total_images / self.frame_interval
                )
                current_gaps = [
                    (-(self.total_images - 1 - i) * gap_in_frames) - 1
                    for i in range(self.total_images)
                ]
                custom_gaps.append(current_gaps)

        if custom_gaps:
            self.set_custom_gaps(custom_gaps)

    @property
    def custom_gaps(self) -> list[list[int]]:
        if self._custom_gaps is None:
            self._custom_gaps = [[-i for i in range(self.total_images, 0, -1)]]
        return self._custom_gaps

    def set_custom_gaps(self, gaps: list[list[int]]):
        self._custom_gaps = gaps

    @cached_property
    def total_images(self) -> int:
        return self.grid_size * self.grid_size

    @cached_property
    def max_gap(self) -> int:
        return (
            max(abs(min(g)) for g in self.custom_gaps if g) if self.custom_gaps else 0
        )

    @cached_property
    def buffer_size(self) -> int:
        return self.max_gap

    def __repr__(self) -> str:
        return (
            f"SeqModelConf("
            f"model_name={self.model_name!r}, fps={self.fps}, "
            f"frame_interval={self.frame_interval}, grid_size={self.grid_size}, "
            f"target_size={self.target_size}, crop_sq={self.crop_sq}, "
            f"windows={self.windows}, use_draw_objs={self.use_draw_objs}, "
            f"custom_gaps={self.custom_gaps}, total_images={self.total_images}, "
            f"max_gap={self.max_gap})"
        )
