from typing import Literal
from collections import deque
from dataclasses import field, dataclass

from ..detections import Direction


@dataclass
class TurningData:
    frame_index: int = 0
    directions: set[Direction] = field(default_factory=set)

    def reset(self):
        self.frame_index = 0
        self.directions = set()

    def update(self, frame_index: int, directions: set[Direction]):
        self.frame_index = frame_index
        self.directions = directions

    def __repr__(self) -> str:
        return f"{self.frame_index}: {Direction.formatter(self.directions)}"


@dataclass
class TurningStats:
    """
    Tracks turning statistics and live turning directions in a race context.
    Provides smoothed angle changes and directional streak analysis.
    """

    FRAME_DELTA_THRESHOLD = 200
    UPDATE_BUFFER_FRAME_THRESHOLD = 25

    nh: int
    fps: float
    frame_interval: int
    frame_index: int = 0
    toward_duration: float = 0.0
    direction_counts: dict[Direction, int] = field(default_factory=dict)
    weighted_angle_queue: deque[float] = field(
        default_factory=lambda: deque([0.0] * 10, maxlen=20)
    )

    ref_data: TurningData = field(default_factory=TurningData)
    live_data: TurningData = field(default_factory=TurningData)

    def __post_init__(self) -> None:
        # Ensure dequeue and sets are properly initialized even if defaults are overridden
        if not isinstance(self.weighted_angle_queue, deque):
            self.weighted_angle_changes = deque([0.0] * 10, maxlen=20)

    @property
    def ref_directions(self):
        return self.ref_data.directions

    @property
    def live_directions(self):
        return self.live_data.directions

    @property
    def is_active(self) -> bool:
        """Turning is true if we have valid directions AND a sufficient streak."""
        return bool(self.ref_data.directions)

    @property
    def min_nh(self):
        return min(self.nh - 1, 5)

    @property
    def toward_nh(self):
        return sum(
            count
            for direction, count in self.direction_counts.items()
            if direction in self.ref_directions
        )

    @property
    def rate(self) -> float:
        total_nh = sum(self.direction_counts.values())
        return self.toward_nh / total_nh if total_nh > 0 else 0

    def _update_toward_duration(self):
        if self.ref_directions and self.direction_counts:
            if self.toward_nh >= self.min_nh:
                self.toward_duration += self.frame_interval / self.fps
            else:
                self.toward_duration = 0

    # ---------------------- Direction Logic ---------------------- #

    def get_live_turning_directions(
        self,
        n: int = 5,
        tolerance_deg: float = 2.0,
        min_consistent_steps: int = 2,
        max_turn_deg: float = 135.0,
    ) -> set[Direction]:
        """
        Detect a consistent turning motion over recent frames
        and predict the set of possible future directions.
        Parameters
        -------
        n: int
            Number of last sequence to directions to be checked.
        tolerance_deg: float
            Degree to consider turning directions.
        min_consistent_steps: int
            Minimum number of frames to consider turning directions.
        max_turn_deg: float
            The maximum degree to consider turning directions.

        Returns
        -------
        set[Direction]
            Directions lying inside the computed turning arc.
        """
        if len(self.weighted_angle_queue) < n:
            return set()

        avg_angle_per_frame = list(self.weighted_angle_queue)[-n:]
        if len(avg_angle_per_frame) < min_consistent_steps + 1:
            return set()

        # Compute all deltas
        all_deltas = [
            Direction.circular_delta(avg_angle_per_frame[i - 1], avg_angle_per_frame[i])
            for i in range(1, len(avg_angle_per_frame))
        ]

        is_positive = False
        is_negative = False

        # Case 1: Sudden turn after stability
        if abs(all_deltas[-1]) > tolerance_deg:
            is_stable_before = all(abs(d) < tolerance_deg for d in all_deltas[:-1])
            if is_stable_before:
                is_positive = all_deltas[-1] > 0
                is_negative = all_deltas[-1] < 0
            else:
                # Case 2: Progressive turn
                significant = [d for d in all_deltas[-2:] if abs(d) > tolerance_deg]
                if len(significant) >= min_consistent_steps:
                    last_sig = significant[-min_consistent_steps:]
                    is_positive = all(d > 0 for d in last_sig)
                    is_negative = all(d < 0 for d in last_sig)

        if not (is_positive or is_negative):
            return set()

        direction_sign = 1 if is_positive else -1
        last_avg = avg_angle_per_frame[-1]

        # Compute arc boundaries
        start_angle = last_avg
        end_angle = (last_avg + direction_sign * max_turn_deg) % 360

        def in_arc(d_angle: float) -> bool:
            diff = (d_angle - start_angle + 360) % 360
            end_diff = (end_angle - start_angle + 360) % 360
            return (
                0 <= diff <= end_diff if direction_sign > 0 else 0 <= end_diff <= diff
            )

        # Collect directions within arc
        candidates = {d for d in Direction if in_arc(d.angle)}
        return candidates

    def set(
        self,
        frame_index: int,
        direction_counts: dict[Direction, int],
    ) -> None:
        self.frame_index = frame_index
        self.direction_counts = direction_counts

        weighted_angle = Direction.weighted_direction_average_angle(direction_counts)
        if weighted_angle:
            self.weighted_angle_queue.append(weighted_angle)

        directions = self.get_live_turning_directions()
        self.live_data.update(self.frame_index, directions)

        frame_delta = frame_index - self.ref_data.frame_index
        if not directions:
            if frame_delta > self.FRAME_DELTA_THRESHOLD:
                self.ref_data.reset()
            return

        if not self.is_active:
            self.ref_data.update(frame_index, directions)

        if frame_delta > self.FRAME_DELTA_THRESHOLD:
            self.ref_data.update(frame_index, directions)
            return

        if (
            frame_delta > self.UPDATE_BUFFER_FRAME_THRESHOLD
            or directions == self.ref_directions
        ):
            self.ref_data.update(frame_index, directions)
            return

    def is_turning(self, mode: Literal["any", "most", "all"] = "any") -> bool:
        """
        Check if the current detection is turning toward `self.directions`.

        mode:
            - "any"  → True if at least one direction in direction_counts
                       is inside self.directions
            - "most" → True if a majority of counts belong to self.directions
            - "all"  → True if every counted direction is inside self.directions
        """
        if not self.direction_counts or not self.ref_directions:
            return False

        total = sum(self.direction_counts.values())
        if total == 0:
            return False

        toward = sum(
            count
            for direction, count in self.direction_counts.items()
            if direction in self.ref_directions
        )

        if mode == "any":
            return toward > 0
        elif mode == "most":
            return toward > total / 2
        elif mode == "all":
            return toward == total
        else:  # defensive fallback
            raise ValueError(f"Invalid mode: {mode!r}")

    def __repr__(self) -> str:
        """
        Detailed YAML-style representation of TurningStats for debugging.
        Shows key runtime metrics and current turning state.
        """
        return (
            "TurningStats:\n"
            f"  active: {self.is_active}\n"
            f"  rate: {self.rate:.2f}\n"
            f"  toward_duration: {self.toward_duration:.2f}s\n"
            f"  turning:\n"
            f"    any:  {self.is_turning('any')}\n"
            f"    most: {self.is_turning('most')}\n"
            f"    all:  {self.is_turning('all')}\n"
            f"  ref_stats:  {self.ref_data}\n"
            f"  live_stats: {self.live_data}\n"
            f"  weighted_angle_changes: {', '.join(f'{angle:.2f}' for angle in list(self.weighted_angle_queue)[-5:])}\n"
        )
