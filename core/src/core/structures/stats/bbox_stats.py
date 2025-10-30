import numpy as np
from dataclasses import dataclass, field

from ..detections import BoundingBox


@dataclass
class BBoxStats:
    bboxes: list = field(default_factory=list)
    areas: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    widths: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    heights: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    # ---- Hard limits ----
    min_lower: float = 1000.0  # hard lower cutoff
    max_upper: float = 8000.0  # hard upper cutoff
    # ---- IQR stats ----
    lower: float = 0.0
    upper: float = 0.0
    iqr: float = 0.0
    q1: float = 0.0
    q3: float = 0.0
    max_lateral_distance: float = 0.0
    lower_factor: float = 0.75
    upper_factor: float = 2.0

    # ---------------- Inlier Access ----------------
    @property
    def inlier_bboxes(self) -> list[BoundingBox]:
        return [bb for bb in self.bboxes if self.is_area_inlier(bb.area)]

    @property
    def inlier_areas(self) -> np.ndarray:
        """Return areas within the acceptable IQR-based range."""
        if self.areas.size == 0:
            return np.array([])
        return self.areas[(self.areas >= self.lower) & (self.areas <= self.upper)]

    @property
    def inlier_widths(self) -> np.ndarray:
        return np.array([bb.width for bb in self.inlier_bboxes], dtype=float)

    @property
    def inlier_heights(self) -> np.ndarray:
        return np.array([bb.height for bb in self.inlier_bboxes], dtype=float)

    def min_area(self, inlier: bool = True) -> int:
        areas = self.inlier_areas if inlier else self.areas
        return int(areas.min()) if areas.size > 0 else 0

    def max_area(self, inlier: bool = True) -> int:
        areas = self.inlier_areas if inlier else self.areas
        return int(areas.max()) if areas.size > 0 else 0

    def avg_size(self, inlier: bool = True) -> float:
        widths, heights = (
            (self.inlier_widths, self.inlier_heights)
            if inlier
            else (self.widths, self.heights)
        )
        if widths.size == 0 or heights.size == 0:
            return 0.0
        return (np.median(widths) + np.median(heights)) / 2

    # ---------------- Update & Reset ----------------
    def update(
        self,
        bboxes: list,  # expects BoundingBox list
        lower_factor: float = 0.75,
        upper_factor: float = 2.0,
    ):
        if not bboxes:
            self.reset()
            return

        self.bboxes = bboxes
        self.lower_factor = lower_factor
        self.upper_factor = upper_factor

        values = [(bb.area, bb.width, bb.height) for bb in bboxes]
        self.areas, self.widths, self.heights = (
            np.array(v, dtype=float) for v in zip(*values)
        )

        self.q1, self.q3 = np.percentile(self.areas, [25, 75])
        self.iqr = self.q3 - self.q1

        if self.iqr < 1e-6:
            # Too narrow distribution → fallback to raw min/max
            raw_min, raw_max = self.min_area(False), self.max_area(False)
            self.lower = max(self.min_lower, raw_min)
            self.upper = min(self.max_upper, raw_max)
        else:
            dynamic_lower = self.q1 - self.iqr * self.lower_factor
            dynamic_upper = self.q3 + self.iqr * self.upper_factor
            self.lower = min(self.min_lower, dynamic_lower)
            self.upper = max(self.max_upper, dynamic_upper)

        self.max_lateral_distance = BoundingBox.get_max_lateral_distance(bboxes)

    def is_area_inlier(self, area: float) -> bool:
        return self.lower <= area <= self.upper

    def reset(self):
        self.bboxes.clear()
        self.areas = np.array([], dtype=float)
        self.widths = np.array([], dtype=float)
        self.heights = np.array([], dtype=float)
        self.lower = 0.0
        self.upper = 0.0
        self.iqr = 0.0
        self.q1 = 0.0
        self.q3 = 0.0
        self.max_lateral_distance = 0.0
        self.lower_factor = 0.75
        self.upper_factor = 2.0

    def __repr__(self) -> str:
        return (
            "BBoxStats:\n"
            f"  raw_area:\n"
            f"    min: {self.min_area(False)}\n"
            f"    max: {self.max_area(False)}\n"
            f"  inlier_area:\n"
            f"    min: {self.min_area()}\n"
            f"    max: {self.max_area()}\n"
            f"  q1: {self.q1:.2f}\n"
            f"  q3: {self.q3:.2f}\n"
            f"  iqr: {self.iqr:.2f}\n"
            f"  lower: {self.lower:.2f}\n"
            f"  upper: {self.upper:.2f}\n"
            f"  max_lateral_distance: {self.max_lateral_distance:.2f}\n"
            f"  lower_iqr_factor: {self.lower_factor:.2f}\n"
            f"  upper_iqr_factor: {self.upper_factor:.2f}"
        )
