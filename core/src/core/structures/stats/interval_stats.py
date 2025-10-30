from __future__ import annotations

from typing import Any
from dataclasses import dataclass, field


@dataclass
class IntervalStats:
    type: str
    frame_interval: int
    preload_mode: bool = False
    intervals: dict[str | int, list[tuple[int, int]]] = field(default_factory=dict)
    last_seen: dict[str | int, int] = field(default_factory=dict)

    def record(self, frame_index: int, key: str | int | None = None):
        """
        Record or replay events depending on mode.

        Live mode:
            record(key, frame_index)
        Preload mode:
            record(frame_index)
            → updates last_seen based on loaded intervals automatically
        """
        if self.preload_mode:
            for k, intervals in self.intervals.items():
                for start, end in intervals:
                    if start <= frame_index <= end:
                        self.last_seen[k] = frame_index
                        break
                    elif end < frame_index:
                        self.last_seen[k] = end
            return

        # --- Live recording mode ---
        if key is None:
            raise ValueError("key must be provided when preload_mode=False")

        if key not in self.last_seen:
            # First detection
            self.intervals.setdefault(key, []).append((frame_index, frame_index))
        else:
            last_start, last_end = self.intervals[key][-1]
            if frame_index - last_end <= self.frame_interval:
                # extend last interval
                self.intervals[key][-1] = (last_start, frame_index)
            else:
                # new interval
                self.intervals[key].append((frame_index, frame_index))

        # update last seen
        self.last_seen[key] = frame_index

    def load(self, data: dict[str, Any]) -> bool:
        """Load only the interval data from a dictionary (safe parse)."""
        self.reset()
        section = data.get(self.type, {})
        self.preload_mode = True
        for key, pairs in section.items():
            if not isinstance(pairs, list):
                continue
            valid_pairs = []
            for pair in pairs:
                if (
                    isinstance(pair, (list, tuple))
                    and len(pair) == 2
                    and all(isinstance(x, (int, float)) for x in pair)
                ):
                    valid_pairs.append((int(pair[0]), int(pair[1])))
                else:
                    print(
                        f"[IntervalStats.load] ⚠️ Skipping invalid pair for key '{key}': {pair}"
                    )
            if valid_pairs:
                self.intervals[key] = valid_pairs
        return True

    def get_latest_interval_duration(
        self, fps: float, key: str | int, frame_index: float = None
    ) -> float | None:
        """Return duration (in seconds) of the latest recorded interval for the given event."""
        intervals = self.intervals.get(key)
        if not intervals:
            return None  # no interval recorded yet

        start, end = intervals[-1]

        if frame_index is not None:
            end = frame_index

        duration_frames = end - start + 1
        return duration_frames / fps

    def is_live(self, key: str | int, current_frame: int) -> bool:
        """
        Check if the given event is currently ongoing (live).

        Returns True if the event was seen within the allowed frame_interval,
        meaning the interval hasn't yet ended.
        """
        last_seen = self.last_seen.get(key)
        if last_seen is None:
            return False
        return (current_frame - last_seen) <= self.frame_interval

    def reset(self) -> None:
        """Clear all stored intervals and last_seen state."""
        self.intervals = {}
        self.last_seen = {}

    def is_within_frame(self, key: str | int, frame_index: int) -> bool:
        return self.last_seen.get(key, -1) == frame_index

    def get_active_keys(self, frame_index: int) -> list[str | int]:
        """
        Return a list of keys whose intervals include the given frame_index.
        Optimized: search intervals in reverse order (latest first).
        """
        active = []
        for k, intervals in self.intervals.items():
            for start, end in reversed(intervals):
                if frame_index < start:
                    continue  # frame is before this interval, keep checking earlier ones
                elif start <= frame_index <= end:
                    active.append(k)
                    break  # key is active, stop checking this key
                else:
                    break  # since intervals are chronological, no need to check older ones
        return active
