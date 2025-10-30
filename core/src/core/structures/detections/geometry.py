from __future__ import annotations


import yaml
import math
from enum import IntEnum
from typing import Iterable
from functools import lru_cache
from itertools import combinations
from statistics import mean, pstdev
from dataclasses import dataclass, asdict


class Direction(IntEnum):
    LEFT = 1
    FL = 2
    FRONT = 3
    FR = 4
    RIGHT = 5
    BR = 6
    BACK = 7
    BL = 8

    @property
    def angle(self) -> int:
        # FRONT should be 0°, values increase clockwise by 45°
        # shift so FRONT (3) maps to 0°
        return ((self.value - 3) % 8) * 45

    def __str__(self):
        return self.name

    @staticmethod
    def formatter(
        data: list[Direction]
        | set[Direction]
        | list[tuple[Direction, int | float]]
        | dict[Direction, int | float],
    ) -> str:
        if isinstance(data, dict):
            return " | ".join(f"{k}: {v}" for k, v in data.items())
        elif isinstance(data, list):
            if data and isinstance(data[0], tuple):  # list of (Direction, value)
                return " | ".join(f"{k}: {v}" for k, v in data)
            else:  # list of Direction
                return " | ".join(str(d) for d in data)
        elif isinstance(data, set):
            return " | ".join(str(d) for d in data)
        return ""

    @staticmethod
    def fuzzy_match(name: str) -> Direction | None:
        """Fuzzy match a possibly abbreviated or prefixed direction name."""
        name = name.upper()

        if name in Direction.all_cases():
            return Direction[name]

        if name in {"OTHERS", "OTHER"}:
            return None

        # Map short aliases manually
        alias_map = {
            "LEFT": {"L"},
            "RIGHT": {"R"},
            "FRONT": {"F"},
            "BACK": {"B"},
            "FL": {"FRONTLEFT", "LEFTFRONT", "FLEFT"},
            "FR": {"FRONTRIGHT", "RIGHTFRONT", "FRIGHT"},
            "BL": {"BACKLEFT", "LEFTBACK", "BLEFT"},
            "BR": {"BACKRIGHT", "RIGHTBACK", "BRIGHT"},
        }

        for alias in alias_map:
            if name in alias_map[alias]:
                return Direction[alias]

        # Try ending match (e.g., 'TLEFT' → 'LEFT')
        for direction in Direction.DIAGONALS():
            if name.endswith(direction.name):
                return direction

        for direction in [*Direction.LATERALS(), *Direction.DEPTHS()]:
            if name.endswith(direction.name[0]) and len(name) <= 3:
                return direction

        return None

    @staticmethod
    def are_adjacent(directions: set[Direction]) -> bool:
        if len(directions) <= 1:
            return True

        total = len(Direction)  # = 8
        mask = 0
        for d in directions:
            mask |= 1 << (d.value - 1)

        n = len(directions)
        for start in range(total):
            # build an n-bit consecutive mask
            consecutive_mask = ((1 << n) - 1) << start
            # wrap around the circle of `total` bits
            full_mask = (1 << total) - 1
            consecutive_mask = (
                consecutive_mask | (consecutive_mask >> total)
            ) & full_mask
            if consecutive_mask == mask:
                return True

        return False

    @staticmethod
    def arc_through_all(directions: Iterable[Direction]) -> float:
        """
        Find the shortest circular arc (degrees) that must be traveled
        to pass through every given direction.
        """
        angles = sorted(d.angle for d in directions)
        if not angles:
            return 0.0
        if len(angles) == 1:
            return 0.0

        # Find the largest gap between consecutive angles (including wrap-around)
        gaps = [angles[i + 1] - angles[i] for i in range(len(angles) - 1)]
        gaps.append(360 - (angles[-1] - angles[0]))  # wrap-around
        largest_gap = max(gaps)

        # The arc that passes through all is the complement of the largest gap
        return 360 - largest_gap

    @staticmethod
    def circular_delta(angle1: Direction | float, angle2: Direction | float) -> float:
        """Calculates the shortest signed angular difference between two angles."""
        a1 = angle1.angle if isinstance(angle1, Direction) else angle1
        a2 = angle2.angle if isinstance(angle2, Direction) else angle2
        delta = (a2 - a1 + 180) % 360 - 180
        return delta

    @staticmethod
    def weighted_direction_average_angle(
        direction_counts: dict[Direction, int],
        max_arc_threshold: float = 135.0,
    ) -> float | None:
        """
            Calculates the weighted average angle from a dictionary of direction counts,
            returning None if the directions span an arc larger than the threshold.

        Parameters:
              direction_counts (dict[Direction, int]: Dictionary of direction counts, keyed by direction number
              max_arc_threshold (float): Threshold for the maximum arc angle. Default to 135
        """
        directions = [d for d in direction_counts]
        arc_angle = Direction.arc_through_all(directions)
        if arc_angle > max_arc_threshold:
            return None
        # for a, b in combinations(directions, 2):
        #     delta = abs(Direction.circular_delta(a, b))  # smallest circular delta
        #     if delta > max_arc_threshold:
        #         return None

        total = sum(direction_counts.values())
        if total == 0:
            return None
        x = sum(
            math.cos(math.radians(d.angle)) * c for d, c in direction_counts.items()
        )
        y = sum(
            math.sin(math.radians(d.angle)) * c for d, c in direction_counts.items()
        )
        angle = math.degrees(math.atan2(y, x)) % 360
        return angle

    @classmethod
    def all_cases(cls) -> set[str]:
        return {direction.name for direction in cls}

    @staticmethod
    def from_str(name: str) -> Direction:
        name = name.upper()
        try:
            return Direction[name]
        except KeyError:
            raise ValueError(f"Invalid direction: {name}")

    @classmethod
    @lru_cache(maxsize=1)
    def LATERALS(cls) -> frozenset[Direction]:
        return frozenset({cls.LEFT, cls.RIGHT})

    @classmethod
    @lru_cache(maxsize=1)
    def DEPTHS(cls) -> frozenset[Direction]:
        return frozenset({cls.FRONT, cls.BACK})

    @classmethod
    @lru_cache(maxsize=1)
    def DIAGONALS(cls) -> frozenset[Direction]:
        return frozenset({cls.FL, cls.FR, cls.BL, cls.BR})

    @classmethod
    def get_diagonal(cls, lateral: Direction, depth: Direction) -> Direction | None:
        lookup: dict[tuple[Direction, Direction], Direction] = {
            (cls.LEFT, cls.FRONT): cls.FL,
            (cls.RIGHT, cls.FRONT): cls.FR,
            (cls.LEFT, cls.BACK): cls.BL,
            (cls.RIGHT, cls.BACK): cls.BR,
        }
        return lookup.get((lateral, depth), None)

    @staticmethod
    def infer_toward(dcount: dict[Direction, int]) -> set[Direction]:
        if not dcount:
            return set()

        # Fill missing directions with zero
        counts = {d: dcount.get(d, 0) for d in Direction}
        dirs = list(Direction)
        n = len(dirs)

        best_center: Direction | None = None
        best_key = (-1, -1, -1, -1)  # (sum3, center_count, neighbors_sum, max_neighbor)

        for i, c in enumerate(dirs):
            p = dirs[(i - 1) % n]
            nx = dirs[(i + 1) % n]
            sum3 = counts[p] + counts[c] + counts[nx]
            key = (sum3, counts[c], counts[p] + counts[nx], max(counts[p], counts[nx]))

            if key > best_key:
                best_key = key
                best_center = c

        return best_center.get_adjacent_directions() if best_center else set()

    @classmethod
    def get_valid_directions(
        cls, lateral: Direction | None = None, depth: Direction | None = None
    ) -> set[Direction]:
        if lateral and depth:
            if diagonal := cls.get_diagonal(lateral, depth):
                return {lateral, diagonal, depth}
            return set()
        if lateral:
            return set(lateral.get_adjacent_directions())
        if depth:
            return set(depth.get_adjacent_directions())
        return set()

    def split_components(self) -> tuple[Direction | None, Direction | None]:
        if self.is_diagonal():
            return self.to_lateral(), self.to_depth()
        if self.is_lateral():
            return self, None
        if self.is_depth():
            return None, self
        return None, None  # Should not happen unless enum is extended unexpectedly

    def is_lateral(self) -> bool:
        return self in Direction.LATERALS()

    def is_depth(self) -> bool:
        return self in Direction.DEPTHS()

    def is_diagonal(self) -> bool:
        return self in Direction.DIAGONALS()

    @lru_cache(maxsize=8)
    def get_adjacent_directions(self) -> frozenset[Direction]:
        # Create a list of all directions in order
        directions = list(Direction)
        current_index = directions.index(self)
        total = len(directions)

        prev_dir = directions[(current_index - 1) % total]
        next_dir = directions[(current_index + 1) % total]

        return frozenset({prev_dir, self, next_dir})

    def to_lateral(self) -> Direction:
        if self.value in {1, 2, 8}:  # LEFT, FL, BL
            return Direction.LEFT
        elif self.value in {4, 5, 6}:  # FR, RIGHT, BR
            return Direction.RIGHT
        return self  # FRONT or BACK

    def to_depth(self) -> Direction:
        if self.value in {2, 3, 4}:  # FL, FRONT, FR
            return Direction.FRONT
        elif self.value in {6, 7, 8}:  # BR, BACK, BL
            return Direction.BACK
        return self  # LEFT or RIGHT

    def reverse(self) -> Direction:
        """Return the opposite direction (180 degrees)."""
        total = len(Direction)
        return Direction((self.value + total // 2 - 1) % total + 1)

    @property
    def arrow_offset(self) -> tuple[float, float]:
        match self:
            case Direction.LEFT:
                return -1, 0
            case Direction.RIGHT:
                return 1, 0
            case Direction.BACK:
                return 0, -1
            case Direction.FRONT:
                return 0, 1
            case Direction.FL:
                return -0.7, 0.7
            case Direction.FR:
                return 0.7, 0.7
            case Direction.BL:
                return -0.7, -0.7
            case Direction.BR:
                return 0.7, -0.7

    @property
    def color(self) -> tuple[int, int, int]:
        match self:
            case Direction.LEFT:
                return 255, 255, 0  # **yellow** (bright)
            case Direction.RIGHT:
                return 0, 255, 255  # **cyan** (bright blue-green)
            case Direction.BACK:
                return 255, 0, 0  # **red**
            case Direction.FRONT:
                return 0, 255, 0  # **green**
            case Direction.BR:
                return 0, 125, 125  # **teal** (medium cyan-green)
            case Direction.BL:
                return 125, 125, 0  # **olive** (dark yellow-green)
            case Direction.FR:
                return 0, 125, 255  # **medium blue** (mid-saturated blue)
            case Direction.FL:
                return 255, 125, 0  # **orange**


@dataclass(frozen=True)
class BoundingBox:
    xmin: int
    ymin: int
    xmax: int
    ymax: int

    @staticmethod
    def BLACK_TOP():
        return BoundingBox(0, 0, 640, 56)

    @staticmethod
    def BLACK_BOTTOM():
        return BoundingBox(0, 421, 640, 480)

    @property
    def is_valid(self):
        return self.xmin < self.xmax and self.ymin < self.ymax

    @property
    def center(self) -> tuple[float, float]:
        """Computes the center of the bounding box."""
        cx = (self.xmin + self.xmax) / 2
        cy = (self.ymin + self.ymax) / 2
        return cx, cy

    @property
    def roi(self) -> tuple[slice, slice]:
        """Return the ROI slicing tuple for numpy indexing (y, x)"""
        return slice(self.ymin, self.ymax), slice(self.xmin, self.xmax)

    @property
    def area(self) -> int:
        """Computes the area of the bounding box."""
        return (self.xmax - self.xmin) * (self.ymax - self.ymin)

    @property
    def width(self) -> int:
        """Computes the width of the bounding box."""
        return max(0, self.xmax - self.xmin)

    @property
    def height(self) -> int:
        """Computes the height of the bounding box."""
        return max(0, self.ymax - self.ymin)

    def clamp(self, width: int, height: int) -> BoundingBox:
        """Return a new BoundingBox with coordinates clamped within image bounds."""
        return BoundingBox(
            xmin=max(0, min(width, self.xmin)),
            ymin=max(0, min(height, self.ymin)),
            xmax=max(0, min(width, self.xmax)),
            ymax=max(0, min(height, self.ymax)),
        )

    def relative_direction(self, bb: BoundingBox) -> Direction:
        """Computes the relative direction of bb the self."""
        origin_x, origin_y = self.center
        object_x, object_y = bb.center

        dx, dy = object_x - origin_x, object_y - origin_y
        angle = math.degrees(math.atan2(dy, dx))
        angle = (angle + 360) % 360
        # Adjust so FRONT (y positive) is 0°
        angle = (angle - 90) % 360

        # Quantize into 8 directions
        index = round(angle / 45) % 8
        return list(Direction)[index]

    def distance_to(self, bb: BoundingBox) -> float:
        """Computes the distance between the bb and the self."""
        origin_x, origin_y = self.center
        object_x, object_y = bb.center
        return math.hypot(object_x - origin_x, object_y - origin_y)

    def scale(self, scale_factor: float = 0.5) -> BoundingBox:
        cx, cy = self.center
        width = self.width * scale_factor
        height = self.height * scale_factor

        xmin = int(cx - width / 2)
        ymin = int(cy - height / 2)
        xmax = int(cx + width / 2)
        ymax = int(cy + height / 2)

        return BoundingBox(xmin, ymin, xmax, ymax)

    @classmethod
    def get_union_bb(cls, bb1: BoundingBox, bb2: BoundingBox) -> BoundingBox:
        x_min = min(bb1.xmin, bb2.xmin)
        y_min = min(bb1.ymin, bb2.ymin)
        x_max = max(bb1.xmax, bb2.xmax)
        y_max = max(bb1.ymax, bb2.ymax)

        return cls(x_min, y_min, x_max, y_max)

    @classmethod
    def get_intersection_bb(cls, bb1: BoundingBox, bb2: BoundingBox) -> BoundingBox:
        x_min = max(bb1.xmin, bb2.xmin)
        y_min = max(bb1.ymin, bb2.ymin)
        x_max = min(bb1.xmax, bb2.xmax)
        y_max = min(bb1.ymax, bb2.ymax)

        bb = cls(x_min, y_min, x_max, y_max)
        if bb.is_valid:
            return bb
        else:
            return cls(0, 0, 0, 0)

    @classmethod
    def get_max_lateral_distance(cls, bbs: list[BoundingBox]) -> float:
        centers_x = [bb.center[0] for bb in bbs if bb.is_valid]
        if len(centers_x) < 2:
            return 0.0
        return max(abs(x1 - x2) for x1, x2 in combinations(centers_x, 2))

    @staticmethod
    def get_iou(bb1: BoundingBox, bb2: BoundingBox) -> float:
        """Computes the Intersection over Union (IoU) of two bounding boxes. Intersection Area / Union Area
        Args:
            bb1 (BoundingBox): First bounding box.
            bb2 (BoundingBox): Second bounding box.
        Returns:
            float: IoU value (0.0 to 1.0). overlap / (area of bb1 + area of bb2 - overlap)
        """
        inter_bb = BoundingBox.get_intersection_bb(bb1, bb2)
        if not inter_bb.is_valid:
            return 0.0

        iou = inter_bb.area / float(bb1.area + bb2.area - inter_bb.area)
        return iou

    def get_ioa(self, region_bb: BoundingBox) -> float:
        """Computes the percentage in decimal of the object bounding box overlap on the region bounding box. Intersection Area / Self Area
        Args:
            region_bb (BoundingBox): The region bounding box for checking.
        Returns:
            float: IOA value (0.0 to 1.0), or 0.0 if there is no overlap.
        """
        inter_bb = BoundingBox.get_intersection_bb(self, region_bb)
        if not inter_bb.is_valid:
            return 0.0

        return inter_bb.area / self.area

    def is_in_valid_region(self, threshold: float = 0.9) -> bool:
        """Checks if the bounding box does not overlap too much with black top/bottom bars.

        Args:
            threshold (float): The max threshold that accepts a valid bounding box.

        Returns:
            bool: True if the bounding box is valid.
        """
        top_ioa = self.get_ioa(BoundingBox.BLACK_TOP())
        bottom_ioa = self.get_ioa(BoundingBox.BLACK_BOTTOM())
        return top_ioa < threshold and bottom_ioa < threshold

    def mean_ioa_against(self, bbs: list[BoundingBox]) -> float:
        if not bbs:
            return 0.0

        total_ratio = 0.0
        for bb in bbs:
            total_ratio += bb.get_ioa(region_bb=self)

        return total_ratio / len(bbs)

    def __str__(self):
        return yaml.dump(asdict(self), sort_keys=False, default_flow_style=False)

    @staticmethod
    def is_horizontal_line(
        bbs: list[BoundingBox], variance_threshold: float = 0.25
    ) -> bool:
        """
        Checks if bounding boxes tend to form a horizontal line.

        Args:
            bbs (list[BoundingBox]): List of bounding boxes.
            variance_threshold (float): Maximum std dev of y centers
                relative to mean height to still count as a line.

        Returns:
            bool: True if the boxes are roughly aligned horizontally.
        """
        valid_bbs = [bb for bb in bbs if bb.is_valid]
        if len(valid_bbs) < 2:
            return False

        centers_y = [bb.center[1] for bb in valid_bbs]
        avg_height = mean([bb.height for bb in valid_bbs])
        std_y = pstdev(centers_y)

        return std_y < variance_threshold * avg_height
