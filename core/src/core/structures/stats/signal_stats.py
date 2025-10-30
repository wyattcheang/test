from __future__ import annotations

import random
import shutil
import logging
from itertools import product

import pandas as pd
import seaborn as sns
from pathlib import Path
from datetime import datetime
from collections import deque
from typing import Any, Literal
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from dataclasses import dataclass, field


COLOR_MAP = {
    "TRG": "green",  # greenish
    "ONT": "yellow",  # yellowish
    "ENT": "orange",  # orange-ish
    "NOT": "blue",  # blueish
    "CANCEL": "red",  # reddish
}


@dataclass
class Signal:
    name: str
    current: float = 0.0
    previous: float = 0.0


@dataclass
class Intersection:
    frame: int
    rising_signal: Signal
    falling_signal: Signal
    frame_interval: int

    @property
    def cross_score(self) -> float:
        """The Y-value (score) where the signals intersect."""
        coord = self.coordinate
        return round(coord[1], 2) if coord else 0.0

    @property
    def coordinate(self) -> tuple[float, float] | None:
        dx = self.rising_signal.current - self.rising_signal.previous
        dy = self.falling_signal.current - self.falling_signal.previous

        denominator = dx - dy
        if denominator == 0:
            return None

        x = (
            self.frame
            - self.frame_interval
            * (self.rising_signal.current - self.falling_signal.current)
            / denominator
        )
        y = self.rising_signal.current + dx * (x - self.frame) / self.frame_interval
        return x, y

    @property
    def x(self) -> float | None:
        return self.coordinate[0] if self.coordinate else None

    @property
    def y(self) -> float | None:
        return self.coordinate[1] if self.coordinate else None

    @property
    def name(self) -> str:
        return f"{self.rising_signal.name} x {self.falling_signal.name}"

    @property
    def to_dict(self) -> dict:
        return {
            "type": "intersection",
            "property": self.name,
            "frame": self.frame,
            "is_trigger": True,
            "score": self.rising_signal.current,
            "created_at": datetime.now().isoformat(),
        }

    def __hash__(self):
        return hash((self.frame, self.rising_signal.name, self.falling_signal.name))

    @classmethod
    def detect(
        cls,
        frame: int,
        frame_interval: int,
        rising_signal: Signal,
        falling_signal: Signal,
        threshold: float | None = None,
        margin: float = 0.01,
        weak_threshold: float = 0.05,
    ):
        # crossover logic
        crossed = (
            rising_signal.previous < falling_signal.previous
            and rising_signal.current >= falling_signal.current
        )

        if threshold is not None:
            min_val = threshold - margin
            crossed = (
                crossed
                and rising_signal.current >= min_val
                and falling_signal.current >= min_val
            )

        if crossed:
            if (
                rising_signal.current < weak_threshold
                or falling_signal.current < weak_threshold
            ):
                return None

            return cls(
                frame=frame,
                rising_signal=rising_signal,
                falling_signal=falling_signal,
                frame_interval=frame_interval,
            )

        return None


@dataclass
class SignalStats:
    """
    Encapsulates both EMA and raw signal histories, and handles plotting.
    Used by trackers like BendStretchTracker, ENT/ONT trackers, etc.
    """

    labels: list[str]
    color_map: dict[str, str] = field(default_factory=lambda: COLOR_MAP)
    alpha: float = 0.2
    frame_index: int = 0
    frame_interval: int = 5
    frame_samples: int = 100
    ax: plt.Axes = field(init=False)
    fig: plt.Figure = field(init=False)
    intersections: list[Intersection] = field(default_factory=list)
    ema_history: list[tuple[int, dict[str, float]]] = field(default_factory=list)
    raw_history: list[tuple[int, dict[str, float]]] = field(default_factory=list)
    logger: Any = None

    # -----------------------------
    # --- Init / Setup ---
    # -----------------------------
    def __post_init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
        self._init_label_colors()
        self.raw_signal_queues = {label: deque(maxlen=10) for label in self.labels}
        self.ema_signal_queues = {label: deque(maxlen=10) for label in self.labels}
        with sns.axes_style("whitegrid"):
            self.fig, self.ax = plt.subplots(figsize=(12, 6))
            sns.despine(left=True, bottom=True)

    def get_history(
        self, is_raw: bool = False, is_live: bool = False
    ) -> list[tuple[int, dict[str, float]]]:
        """Return the latest 100 frames of history."""
        history = self.raw_history if is_raw else self.ema_history

        if is_live and len(history) > self.frame_samples:
            return history[-self.frame_samples :]
        return history

    def _init_label_colors(self):
        """Sync COLOR_MAP with current labels.
        - Drop colors for labels not in use
        - Reuse unused predefined colors first
        - Assign new unique/random colors if needed
        """
        # Filter COLOR_MAP to only keep valid labels
        current_map = {
            label: color
            for label, color in self.color_map.items()
            if label in self.labels
        }

        # Find colors defined but not used by any current label (reusable)
        reusable_colors = [
            color for label, color in self.color_map.items() if label not in self.labels
        ]

        used_colors = set(current_map.values())

        # Initialize missing labels
        for label in self.labels:
            if label not in current_map:
                if reusable_colors:
                    color = reusable_colors.pop(0)
                else:
                    # Use a color from matplotlib's tab10 if available, else random RGB
                    color_pool = list(plt.colormaps["tab10"].colors)
                    available = [c for c in color_pool if c not in used_colors]
                    color = (
                        random.choice(available)
                        if available
                        else (random.random(), random.random(), random.random())
                    )
                current_map[label] = color
                used_colors.add(color)

        # Replace the class color map
        self.color_map = current_map
        self.logger.debug(f"Initialized label colors: {self.color_map}")

    # -----------------------------
    # --- Public Methods ---
    # -----------------------------
    def update(self, frame_index: int, raw_scores: dict[str, float]):
        self.frame_index = frame_index
        ema_scores = {label: 0.0 for label in self.labels}
        """Append signal values for a new frame."""
        self.raw_history.append((frame_index, raw_scores))
        self.ema_history.append((frame_index, ema_scores))

        for label in self.labels:
            prev_ema_score = (
                self.ema_signal_queues[label][-1]
                if self.ema_signal_queues[label]
                else 0
            )
            ema_scores[label] = (
                self.alpha * raw_scores[label] + (1 - self.alpha) * prev_ema_score
            )

            self.raw_signal_queues[label].append(raw_scores[label])
            self.ema_signal_queues[label].append(ema_scores[label])

        self.raw_history.append((frame_index, raw_scores))
        self.ema_history.append((frame_index, ema_scores))
        self._process_intersections()

    def save(self, path: Path) -> bool:
        """Save current plot image."""
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists() and path.is_dir():
                shutil.rmtree(path)
            self.fig.savefig(path, dpi=480, bbox_inches="tight")
            plt.close(self.fig)
            return True
        except Exception as e:
            self.logger.info(f"Failed to save signal plot. {e}")
            return False

    # -----------------------------
    # --- Internal Helpers ---
    # -----------------------------

    def get_score(self, label: str, is_raw: bool = False) -> float:
        q = self.get_queue(label=label, is_raw=is_raw)
        return q[-1] if q else 0.0

    def get_queue(self, label: str, is_raw: bool = False) -> deque[float]:
        if not self._is_label_exists(label):
            return deque()
        queue = self.raw_signal_queues if is_raw else self.ema_signal_queues
        return queue[label]

    def _process_intersections(self, is_raw: bool = False):
        for rising_label, falling_label in product(self.labels, self.labels):
            if rising_label == falling_label:
                continue

            queue = self.raw_signal_queues if is_raw else self.ema_signal_queues
            rising_queue = queue[rising_label]
            falling_queue = queue[falling_label]

            if len(rising_queue) < 2 or len(falling_queue) < 2:
                return

            rising_score = Signal(
                name=rising_label,
                current=rising_queue[-1],
                previous=rising_queue[-2],
            )
            falling_score = Signal(
                name=falling_label,
                current=falling_queue[-1],
                previous=falling_queue[-2],
            )

            if intersection := Intersection.detect(
                frame=self.frame_index,
                frame_interval=self.frame_interval,
                rising_signal=rising_score,
                falling_signal=falling_score,
            ):
                if intersection not in self.intersections:
                    self.intersections.append(intersection)

    def get_intersections(self, frame_index: int | None = None) -> list[Intersection]:
        if not self.intersections:
            return []

        # copy reference once (safe from concurrent mutation)
        intersections = list(self.intersections)
        last_intersection = intersections[-1]

        # explicit None check (allows frame_index = 0)
        if frame_index is None:
            frame_index = last_intersection.frame

        if frame_index is None:
            return []

        return [i for i in reversed(intersections) if i.frame == frame_index]

    def get_intersection(
        self, rising_label: str, falling_label: str
    ) -> Intersection | None:
        # both labels must exist
        if not all(map(self._is_label_exists, (rising_label, falling_label))):
            return None

        for i in self.get_intersections():
            r = getattr(i.rising_signal, "name", None)
            f = getattr(i.falling_signal, "name", None)
            if r == rising_label and f == falling_label:
                return i
        return None

    def _is_label_exists(self, label: str) -> bool:
        if label not in self.labels:
            self.logger.warning(f"{label} not in {self.labels}")
            return False
        return True

    def get_df(self, is_live: bool = True) -> pd.DataFrame:
        """Construct a combined EMA/Raw DataFrame for plotting."""
        ema_data = self.get_history(is_live=is_live)
        raw_data = self.get_history(is_live=is_live, is_raw=True)

        if not ema_data or not raw_data:
            return pd.DataFrame()

        # Pre-allocate lists for vectorized DataFrame creation
        frames = []
        scores = []
        signals = []
        types = []

        for (frame, ema_scores), (_, raw_scores) in zip(ema_data, raw_data):
            for label in self.labels:
                # EMA entry
                frames.append(frame)
                scores.append(ema_scores.get(label, 0))
                signals.append(label)
                types.append("EMA")

                # Raw entry
                frames.append(frame)
                scores.append(raw_scores.get(label, 0))
                signals.append(label)
                types.append("Raw")

        # Create DataFrame from arrays (much faster than list of dicts)
        return pd.DataFrame(
            {"Frame": frames, "Score": scores, "Signal": signals, "Type": types}
        )

    def build_full_graph(
        self,
        title: str = "Sequence Signal EMA Graph",
        xlabel: str = "Frame",
        ylabel: str = "Confidence",
        draw_intersection: bool = True,
    ) -> Axes:
        """build the signal graph based on the current state of the signals."""
        df = self.get_df(is_live=False)
        if df.empty:
            self.logger.info("No signals found. Failed to build full graph.")
            return self.ax
        self.ax.clear()

        max_y = int(float(df["Frame"].max()))
        min_y = int(float(df["Frame"].min()))
        min_y = max(max_y - 10000, min_y)
        interval = (max_y - min_y + 1) / 5
        self.fig, self.ax = plt.subplots(figsize=(interval * 0.1, 6))
        self.draw_signal(
            ax=self.ax, title=title, xlabel=xlabel, ylabel=ylabel, is_live=False
        )
        if draw_intersection:
            self.draw_intersections(ax=self.ax, is_live=False)
        self.ax.set_xticks(ticks=range(int(min_y), int(max_y) + 1, self.frame_samples))
        return self.ax

    def post_build_graph(self):
        # Set x-ticks every 100 frames
        self.fig.tight_layout()
        plt.draw()

    @staticmethod
    def markup(
        ax: Axes,
        x: float,
        y: float,
        color: str,
        label: str,
        style: Literal["line", "circle"] = "line",
        label_offset: tuple[float, float] = (0.0, 0.0),
    ):
        """Draw markers on the graph with labels and arrows.

        Args:
            ax (matplotlib.axes.Axes): The axes to draw the markers on.
            x (float): The x-coordinate of the marker.
            y (float): The y-coordinate of the marker.
            color (str): The color of the marker and label.
            label (str): The label text for the marker.
            style (str): The style of the marker ('line' or 'circle').
            label_offset (tuple[float, float]): Offset for the label position.
        """
        offset_x, offset_y = label_offset

        if style == "line":
            ax.axvline(x=x, color=color, linestyle="--", linewidth=1)
        elif style == "circle":
            ax.plot(x, y, marker="o", markersize=6, color=color)

        ax.annotate(
            label,
            xy=(x, y),
            xytext=(x + offset_x, y - offset_y),
            arrowprops=dict(facecolor=color, arrowstyle="->", lw=0.8),
            ha="left",
            fontsize=6,
            color=color,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8),
        )

    def save_signal_plot(self, path: Path | None = None) -> bool:
        self.post_build_graph()
        try:
            # Ensure the parent directory exists
            path.parent.mkdir(parents=True, exist_ok=True)

            # If a directory exists with the same name as the target file, remove it
            if path.exists() and path.is_dir():
                import shutil

                self.logger.info(
                    f"Path {path} is a directory. Removing it before saving plot."
                )
                shutil.rmtree(path)

            self.fig.savefig(path, dpi=480, bbox_inches="tight")
            plt.close(self.fig)
            return True

        except Exception as e:
            self.logger.info(f"Failed to save full history plot. {e}")
            return False

    def draw_signal_with_intersections(
        self,
        ax: plt.Axes,
        is_live: bool = True,
        title: str = "Sequence Signal EMA Graph",
        xlabel: str = "Frame",
        ylabel: str = "Confidence",
        skip_rising_labels: list[str] | None = None,
        skip_falling_labels: list[str] | None = None,
    ) -> tuple[int, int]:
        """Draw signal curves and intersections together."""
        min_frame, max_frame = self.draw_signal(
            ax=ax,
            is_live=is_live,
            title=title,
            xlabel=xlabel,
            ylabel=ylabel,
        )

        if min_frame == 0 and max_frame == 0:
            return min_frame, max_frame  # nothing to draw

        self.draw_intersections(
            ax=ax,
            is_live=is_live,
            min_frame=min_frame,
            max_frame=max_frame,
            skip_rising_labels=skip_rising_labels,
            skip_falling_labels=skip_falling_labels,
        )
        return min_frame, max_frame

    def draw_signal(
        self,
        ax: plt.Axes,
        is_live: bool,
        title: str = "Sequence Signal EMA Graph",
        xlabel: str = "Frame",
        ylabel: str = "Confidence",
    ) -> tuple[int, int]:
        """Fast signal graph using Matplotlib (≈20–50x faster than seaborn)."""
        ax.clear()
        df = self.get_df(is_live=is_live)
        if df.empty:
            return 0, 0

        min_frame, max_frame = df["Frame"].agg(["min", "max"])

        # Separate raw and EMA
        df_ema = df[df["Type"] == "EMA"]
        df_raw = df[df["Type"] == "Raw"]

        # Disable interactive redraws
        plt.ioff()

        # Draw raw (dashed, transparent)
        for signal, sub_df in df_raw.groupby("Signal"):
            ax.plot(
                sub_df["Frame"],
                sub_df["Score"],
                linestyle="--",
                alpha=0.3,
                linewidth=1,
                color=self.color_map.get(signal, "gray"),
            )

        # Draw EMA (solid)
        for signal, sub_df in df_ema.groupby("Signal"):
            ax.plot(
                sub_df["Frame"],
                sub_df["Score"],
                linestyle="-",
                linewidth=2,
                label=signal,
                color=self.color_map.get(signal, "gray"),
            )

        # Axes cosmetics
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=8)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.grid(True, linestyle="--", alpha=0.7)
        ax.axhline(y=0.5, color="gray", linestyle="-", alpha=0.5, linewidth=1)

        # Add legend
        ax.legend(title="Signal", frameon=True, framealpha=0.9)
        return min_frame, max_frame

    def draw_intersections(
        self,
        ax: Axes,
        is_live: bool = True,
        min_frame: int | None = None,
        max_frame: int | None = None,
        skip_rising_labels: list[str] | None = None,
        skip_falling_labels: list[str] | None = None,
    ):
        """Draw intersections on the graph.

        Args:
            min_frame (int | None): The minimum number of frames to draw.
            max_frame (int | None): The maximum number of frames to draw.
            is_live (bool): Whether the graph is live or not.
            skip_rising_labels (list[str]): List of labels to skip when drawing. default to ['NOT']
            skip_falling_labels (list[str]): List of labels to skip when drawing. default to ['NOT']
            ax (matplotlib.axes.Axes): The axes to draw the intersections on.
            is_live (bool): If True, use live history; otherwise, use full history.
        """
        if skip_rising_labels is None:
            skip_rising_labels = ["NOT"]
        if skip_falling_labels is None:
            skip_falling_labels = ["NOT"]

        label_positions = []

        for idx, intersect in enumerate(self.intersections):
            if is_live:
                is_above_min = (
                    intersect.frame >= min_frame if min_frame is not None else True
                )
                is_below_max = (
                    intersect.frame <= max_frame if max_frame is not None else True
                )
                if not (is_above_min and is_below_max):
                    continue
            if intersect.rising_signal.name in skip_rising_labels:
                continue
            if intersect.falling_signal.name in skip_falling_labels:
                continue

            x, y = intersect.coordinate
            label = f"{intersect.name}\n{x:.2f} | {y:.2f}"

            # Calculate label offset to spread vertically
            offset_y = 0.1 * (
                len(label_positions) % 2
            )  # stack in blocks of 5, reset stagger
            offset_x = 10

            SignalStats.markup(
                ax,
                x,
                y,
                color="blue",
                label=label,
                style="circle",
                label_offset=(offset_x, offset_y),
            )
            label_positions.append((x + offset_x, y - offset_y))
