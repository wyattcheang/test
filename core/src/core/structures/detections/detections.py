from __future__ import annotations

import re
import cv2
import yaml
import numpy as np
from math import floor
from functools import cached_property
from dataclasses import dataclass, asdict, field

from .geometry import BoundingBox, Direction


@dataclass(kw_only=True)
class BaseDetection:
    """Base class for detection objects."""

    filename: str
    cls_id: int
    score: float
    name: str
    bb: BoundingBox = field(
        default_factory=lambda: BoundingBox(xmin=0, ymin=0, xmax=0, ymax=0)
    )

    @property
    def frame(self) -> int:
        return int(self.filename)

    @staticmethod
    def header() -> list:
        return ["filename", "cls_id", "score", "name", "xmin", "ymin", "xmax", "ymax"]

    @property
    def name_score(self) -> dict:
        return {self.name: self.score}

    def to_dict(self) -> dict:
        return {
            "filename": self.frame,
            "cls_id": self.cls_id,
            "score": self.score,
            "name": self.name,
            "xmin": self.bb.xmin,
            "ymin": self.bb.ymin,
            "xmax": self.bb.xmax,
            "ymax": self.bb.ymax,
        }

    def __hash__(self):
        return hash((self.cls_id, self.score, self.name, self.bb, self.frame))

    def __str__(self):
        return yaml.dump(
            asdict(self), sort_keys=False, default_flow_style=False
        ).strip()


@dataclass
class DetectionResult(BaseDetection):
    batchtag: str | None = None


@dataclass
class ObjectDetection(BaseDetection):
    """Detection object with center coordinates."""

    @property
    def direction(self) -> Direction | None:
        return Direction.fuzzy_match(self.name)

    @property
    def color(self) -> tuple[int, int, int]:
        if direction := self.direction:
            return direction.color
        if self.name == "HORSE":
            return 255, 255, 255
        if self.name == "TRUCK":
            return 0, 0, 0
        if "O" == self.name:
            return 255, 255, 255
        if "S" == self.name:
            return 255, 240, 255

        return 255, 255, 255

    @property
    def cx(self):
        return self.bb.center[0]

    @property
    def cy(self):
        return self.bb.center[1]

    @staticmethod
    def header() -> list:
        return BaseDetection.header()

    @classmethod
    def from_detect_result(cls, detection: DetectionResult):
        return cls(
            filename=detection.filename,
            cls_id=detection.cls_id,
            score=round(detection.score, 3),
            bb=detection.bb,
            name=detection.name.upper(),
        )

    def to_list(self):
        xmin, ymin, xmax, ymax = self.bb.xmin, self.bb.ymin, self.bb.xmax, self.bb.ymax
        return [
            self.cls_id,
            self.score,
            xmin,
            ymin,
            xmax,
            ymax,
            self.name,
            self.cx,
            self.cy,
        ]

    def to_dict(self) -> dict:
        return super().to_dict()

    def __hash__(self):
        return hash(
            (
                self.cls_id,
                self.score,
                self.name,
                self.bb,
                self.frame,
                self.cx,
                self.cy,
            )
        )

    def get_arrow_coordinate(
        self, scale_factor: float = 1.0, arrow_length: int = 25
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        scaled_bb = self.bb.scale(scale_factor=scale_factor)
        center_x = floor(scaled_bb.center[0])

        start = (center_x, scaled_bb.ymin - arrow_length)

        if not (direction := self.direction):
            return start, start

        offset = direction.arrow_offset
        end = (
            int(start[0] + offset[0] * arrow_length),
            int(start[1] + offset[1] * arrow_length),
        )
        return start, end

    def draw(
        self,
        frame: np.ndarray,
        label: str | None = None,
        inward_color: tuple[int, int, int] | None = None,
    ) -> np.ndarray:
        label = label or self.name
        h, w = frame.shape[:2]

        # Clamp coordinates
        p1 = (max(0, self.bb.xmin), max(0, self.bb.ymin))
        p2 = (min(w - 1, self.bb.xmax), min(h - 1, self.bb.ymax))

        # Label position adjustment
        label_org = (p1[0], max(10, p1[1] - 5))

        # Draw text
        cv2.putText(
            img=frame,
            text=label,
            org=label_org,
            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=0.5,
            color=self.color,
            thickness=1,
            lineType=cv2.LINE_AA,
        )

        # Draw rectangle
        cv2.rectangle(
            img=frame,
            pt1=p1,
            pt2=p2,
            color=self.color,
            thickness=2,
            lineType=cv2.LINE_AA,
        )

        if inward_color:
            inset = 2
            nested_p1 = (p1[0] + inset, p1[1] + inset)
            nested_p2 = (p2[0] - inset, p2[1] - inset)
            cv2.rectangle(
                img=frame,
                pt1=nested_p1,
                pt2=nested_p2,
                color=inward_color,
                thickness=2,
                lineType=cv2.LINE_AA,
            )

        return frame

    def __str__(self):
        return yaml.dump(
            asdict(self), sort_keys=False, default_flow_style=False
        ).strip()


@dataclass(kw_only=True)
class SequenceDetection(BaseDetection):
    """Detection object with sequence information."""

    window: int

    @classmethod
    def from_detect_result(cls, detection: DetectionResult):
        return cls(
            filename=detection.filename,
            cls_id=detection.cls_id,
            score=round(detection.score, 2),
            bb=detection.bb,
            name=detection.name.upper(),
            window=int(detection.batchtag) if detection.batchtag else 0,
        )

    @staticmethod
    def header() -> list:
        header = BaseDetection.header() + ["window"]
        return header

        # --- Generic converter ---

    def _convert_to(self, target_cls: type[SequenceDetection]) -> SequenceDetection:
        """Convert this SequenceDetection into another detection type."""
        return target_cls(
            filename=self.filename,
            cls_id=self.cls_id,
            score=self.score,
            name=self.name,
            bb=self.bb,
            window=self.window,
        )

        # --- Typed converters ---

    def to_esd(self) -> ESDDetection:
        return self._convert_to(ESDDetection)

    def to_action(self) -> ActionDetection:
        return self._convert_to(ActionDetection)

    def to_landmark(self) -> LandmarkDetection:
        return self._convert_to(LandmarkDetection)

    def to_bend_stretch(self) -> BendStretchDetection:
        return self._convert_to(BendStretchDetection)

    def to_dict(self) -> dict:
        result = super().to_dict()
        result["window"] = self.window
        return result

    @staticmethod
    def to_signal_dict(
        dets: list[SequenceDetection], labels: list[str]
    ) -> dict[str, float]:
        return {
            label: max(
                (det.score for det in dets if det.name == label),
                default=0.0,
            )
            for label in labels
        }

    def __hash__(self):
        return hash(
            (self.cls_id, self.score, self.name, self.bb, self.frame, self.window)
        )


@dataclass()
class ESDDetection(SequenceDetection):
    _ESD_REGEX = re.compile(r"^T(?P<track>\d{3})(?P<direction>[A-Z]+)$")

    @cached_property
    def _parse_name(self) -> dict[str, str]:
        match = self._ESD_REGEX.match(self.name)
        if not match:
            return {"track": "", "direction": ""}
        return match.groupdict()

    @property
    def track(self) -> int:
        return int(self._parse_name["track"])

    @property
    def direction(self) -> Direction | None:
        if dir_name := self._parse_name.get("direction"):
            return Direction.fuzzy_match(dir_name)
        return None

    @property
    def is_drone(self) -> bool:
        return "DRONE" in self.name


@dataclass()
class ActionDetection(SequenceDetection):
    """Detection object with action information."""

    SPECIAL_CASES = {"NOT", "PRE"}

    @property
    def direction(self) -> Direction | None:
        if self.name not in self.SPECIAL_CASES:
            return Direction.fuzzy_match(self.name.split("_")[0])
        return None

    @property
    def signal(self) -> str:
        if self.name in self.SPECIAL_CASES:
            return self.name
        return self.name.split("_")[1]


@dataclass
class BendStretchDetection(SequenceDetection):
    @cached_property
    def _labels(self) -> set[str]:
        return {name.upper() for name in self.name.split("_")}

    @cached_property
    def is_bend(self) -> bool:
        """Return True if the detection is a bend."""
        return "BEND" in self._labels

    @property
    def is_corner(self) -> bool:
        """Return True if the detection is a corner type (corner-not or corner_stretch)."""
        return "CORNER" in self._labels

    @property
    def is_stretch(self) -> bool:
        """Return True if the detection involves a stretch (stretch or corner_stretch)."""
        return "STRETCH" in self._labels

    @property
    def is_not(self) -> bool:
        """Return True if the detection is a 'not' type (not or corner-not)."""
        return "NOT" in self._labels

    def __str__(self):
        return (
            f"  name         : {self.name}\n"
            f"  label        : {self.name}\n"
            f"  frame        : {self.frame}\n"
            f"  is_bend      : {self.is_bend}\n"
            f"  is_corner    : {self.is_corner}\n"
            f"  is_stretch   : {self.is_stretch}\n"
            f"  is_not       : {self.is_not}\n"
        )

    def __hash__(self):
        return hash((self.frame, self.name))


@dataclass
class LandmarkDetection(SequenceDetection):
    _LANDMARK_REGEX = re.compile(
        r"^T(?P<track>\d{3})D(?P<distance>\d{4})C(?P<course>\d)(?P<status>[A-Z0-9]+)$"
    )

    @cached_property
    def _parsed_name(self) -> dict[str, str]:
        match = self._LANDMARK_REGEX.match(self.name)
        if not match:
            raise ValueError(f"Invalid landmark name format: {self.name}")
        return match.groupdict()

    def __post_init__(self):
        _ = self._parsed_name  # Trigger validation

    @property
    def id(self) -> str:
        return f"T{self.track}D{self.distance}C{self.course}"

    @property
    def track(self) -> str:
        return self._parsed_name["track"]

    @property
    def distance(self) -> int:
        return int(self._parsed_name["distance"])

    @property
    def course(self) -> int:
        return int(self._parsed_name["course"])

    @property
    def status(self) -> str:
        return self._parsed_name["status"]

    @property
    def is_almost_start(self) -> bool:
        """Return True if is TRG, L1, B1, L2, B2, L3"""
        if self.origin <= 2:
            return True
        if self.origin == 3 and self.is_landmark:
            return True
        return False

    @property
    def is_landmark(self) -> bool:
        """Return True if the landmark detection is valid.
        Returns:
            (bool): True if status is 'L'. e.g. T001D2100C0L1 -> True
        """
        return "L" in self.status

    @property
    def is_before_landmark(self) -> bool:
        """Return True if the before landmark detection is valid.
        Returns:
            (bool): True if status is 'L'. e.g. T001D2100C0B1 -> True
        """
        return "B" in self.status

    @property
    def is_not_landmark(self) -> bool:
        return not {"L", "B"}.intersection(self.status)

    @property
    def origin(self) -> int:
        if self.is_landmark or self.is_before_landmark:
            m = re.match(r"[LB](\d+)", self.status)
            if m:
                return int(m.group(1))
        if self.status == "TRG":
            return 0
        return 10

    def __str__(self):
        return (
            f"  landmark_id         : {self.id}\n"
            f"  frame               : {self.frame}\n"
            f"  origin              : {self.origin}\n"
            f"  status              : {self.status}\n"
            f"  is_landmark         : {self.is_landmark}\n"
            f"  is_before_landmark  : {self.is_before_landmark}\n"
            f"  is_not_landmark     : {self.is_not_landmark}\n"
            f"  is_strong_signal    : {self.is_almost_start}\n"
        )

    def __hash__(self):
        return hash((self.id, self.status))
