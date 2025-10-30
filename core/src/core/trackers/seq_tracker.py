import copy
import logging
from pathlib import Path
from matplotlib.axes import Axes

from core.structures.stats import SignalStats
from core.structures.models import TriggerModel
from core.structures.detections import SequenceDetection

from core.types.conf import RaceConf


class BaseSEQTracker:
    def __init__(
        self,
        race_conf: RaceConf,
        alpha: float = 0.2,
        frame_sample: int = 100,
        labels: list[str] | None = None,
        windows: list[int] | None = None,
    ):
        self.alpha = alpha
        self.fps = race_conf.fps
        self.raceid = race_conf.race.raceid
        self.frame_interval = race_conf.frame_interval
        self.labels = labels if labels is not None else []
        self.windows = windows or [16]
        self.frame_samples = frame_sample
        self.logger = logging.getLogger(self.__class__.__name__)

        # State tracking
        self.frame_index = 0
        self.signal_tracker: SignalStats = None
        self.sequences: list[SequenceDetection] = []

        # Signal processing
        self.ont_rising_alert = False
        self.ont_rising_signals: list[TriggerModel] = []
        # self.intersections: list[Intersection] = []

        # Visualization

        self.output_path = race_conf.output_path / "graphs" or Path.cwd() / "graphs"
        self.output_path.mkdir(parents=True, exist_ok=True)
        self.plot_triggers: set[TriggerModel] = set()
        self.signal_tracker = SignalStats(labels=self.labels)

    @property
    def live_history(self) -> list[tuple[int, dict[str, float]]]:
        return self.signal_tracker.get_history(is_live=True, is_raw=False)

    @property
    def ema_signal_queues(self):
        return self.signal_tracker.ema_signal_queues

    @property
    def top_sequence(self) -> SequenceDetection | None:
        """Return the sequence with the highest score."""
        if not self.sequences:
            return None
        return max(self.sequences, key=lambda seq: seq.score)

    @property
    def latest_ont_rising_signal(self) -> TriggerModel | None:
        """Return the latest ONT rising signal."""
        if not self.ont_rising_signals:
            return None
        return self.ont_rising_signals[-1]

    def update_signals(self, dets: list[SequenceDetection]):
        """Update signal state based on a list of SequenceDetection objects."""
        raw_scores = SequenceDetection.to_signal_dict(dets=dets, labels=self.labels)
        self.signal_tracker.update(frame_index=self.frame_index, raw_scores=raw_scores)
        intersections = self.signal_tracker.get_intersections()
        falling_labels = [i.falling_signal.name for i in intersections]
        if "ONT" in falling_labels:
            self.ont_rising_alert = False

    def _process_ont_rised(self):
        latest_ont = self.latest_ont_rising_signal
        ont_speed = self.get_avg_speed("ONT")
        if (
            ont_speed > 0
            and self.is_ont_rising()
            and not self.ont_rising_alert
            and (not latest_ont or not latest_ont.status)
        ):
            self.ont_rising_alert = True
            name = f"ONT Rising{len(self.ont_rising_signals)}"
            trigger = TriggerModel(type="signal", property=name, frame=self.frame_index)
            self.ont_rising_signals.append(trigger)
            self.logger.info(name)

    def is_intersected(self, rising_signal: str, falling_signal: str) -> bool:
        return (
            self.signal_tracker.get_intersection(rising_signal, falling_signal)
            is not None
        )

    def bad_signal_rising(self, is_raw: bool = True) -> bool:
        not_speed = self.get_avg_speed("NOT", is_raw=is_raw)
        cancel_speed = self.get_avg_speed("CANCEL", is_raw=is_raw)
        return not_speed + cancel_speed > 0

    def bad_signal_score(
        self, is_raw: bool = True, labels: list[str] | None = None
    ) -> float:
        labels = labels or ["NOT", "CANCEL"]
        score = 0
        for label in labels:
            score += self.get_score(label, is_raw=is_raw)
        return score

    def _get_window_size(self, second: float):
        """Calculate the number of frames based on the second.

        Args:
            second (float): Second.
        """
        return int(second * self.fps / self.frame_interval)

    # def _add_intersection(self, intersection: Intersection):
    #     """Add an intersection to the tracker.
    #     Args:
    #         intersection (dict): The intersection data to add.
    #     """
    #     already_logged = intersection in self.intersections
    #
    #     if not already_logged:
    #         self.intersections.append(intersection)

    def add_trigger_signal(self, trigger: TriggerModel):
        trigger = copy.deepcopy(trigger)
        self.plot_triggers.add(trigger)
        self.plot_triggers = set(self.plot_triggers)

    def get_top_sequence(
        self, windows: list[int] = None
    ) -> tuple[list[SequenceDetection], SequenceDetection | None]:
        """
        Filters sequences by the given window sizes and finds the highest-scoring sequence.

        Args:
            windows (list[int], optional): List of window sizes to filter sequences. Defaults to [16].

        Returns:
            list[SequenceDetection]: A list of filtered sequences matching the given window sizes.
            SequenceDetection | None: The sequence with the highest score (or None if no valid sequences).
        """
        windows = windows or self.windows
        seq_subset = [seq for seq in self.sequences if seq.window in windows]

        if not seq_subset:
            return [], None

        best_sequence = max(seq_subset, key=lambda seq: seq.score)
        return seq_subset, best_sequence

    def get_avg_speed(self, label: str, is_raw: bool = False) -> float:
        """Estimate the speed of score increase for a given label using its queue.

        Args:
            label (str): The signal label (e.g. 'ONT').
            is_raw (bool): Whether to use raw (unsmoothed) signals.

        Returns:
            avg_speed (float): Rate of increase (delta per frame), or 0.0 if not enough data.
        """
        q = self.signal_tracker.get_queue(label, is_raw)
        if len(q) < 2:
            return 0.0
        return sum(q[i + 1] - q[i] for i in range(len(q) - 1)) / (len(q) - 1)

    def get_score(self, label: str, is_raw: bool = False) -> float:
        """Get the current score for a given label.

        Args:
            label (str): The signal label (e.g. 'ONT').
            is_raw (bool): Whether to use raw (unsmoothed) signals.
        Returns:
            current_score (float): The current score for the specified label.
        """
        return self.signal_tracker.get_score(label=label, is_raw=is_raw)

    def is_ont_rising(self) -> bool:
        """
        Check if ONT and ENT signals have intersected based on their EMA scores.

        This function determines whether the ONT and ENT signals have crossed the 0.5 confidence threshold
        in opposite directions, indicating a trigger point.

        Returns:
            bool:
                True if the intersection condition is met based on the direction, False otherwise.
        """
        if self.get_score("ONT") >= 0.5 >= self.get_score("ENT"):
            return True
        else:
            return False

    def _is_within_interval(self, signal_frame: int) -> bool:
        upper_frame = self.frame_index
        lower_frame = self.frame_index - (self.frame_samples * self.frame_interval)
        return lower_frame <= signal_frame <= upper_frame

    # Draw signals and intersections
    # =========================================================
    def draw_signal_graph(
        self,
        ax: Axes,
        title: str = "Sequence Signal EMA Graph",
    ):
        """Build the signal graph based on the current state of the signals.

        Args:
            ax (Axes): The axe object to draw the graph on.
            title (str): Title of the plot. Default is "Sequence Signal EMA Graph".
        """
        min_frame, max_frame = self.signal_tracker.draw_signal_with_intersections(
            ax=ax,
            title=title,
        )
        self._draw_all_triggers(ax, min_frame=min_frame, max_frame=max_frame)

    def _draw_all_triggers(
        self,
        ax: Axes,
        min_frame: int | None = None,
        max_frame: int | None = None,
    ):
        """Draw all labels on the graph.
        Args:
            ax (matplotlib.axes.Axes): The axes to draw the labels on.
        """
        combined_signals = []
        # Add ONT signals
        for idx, signal in enumerate(self.ont_rising_signals):
            label = f"ONT Rising{idx + 1}\n{signal.frame} | {signal.score:.2f}"
            combined_signals.append((signal.frame, label, signal.score, "orange"))

        # Add trigger signals
        for signal in self.plot_triggers:
            label = (
                f"{signal.property}\n{signal.frame}" + f" | {signal.score:.2f}"
                if signal.status
                else ""
            )
            combined_signals.append((signal.frame, label, signal.score, "red"))

        combined_signals.sort(key=lambda x: x[0])
        if min_frame is not None:
            combined_signals = [s for s in combined_signals if s[0] >= min_frame]
        if max_frame is not None:
            combined_signals = [s for s in combined_signals if s[0] <= max_frame]

        prev = (0, 0)
        # Draw signals with stacked vertical positions
        for frame, label, score, color in combined_signals:
            close_count, prev_frame = prev
            too_near = abs(frame - prev_frame) < 100
            offset = close_count + 1 if too_near else 0
            SignalStats.markup(
                ax, frame, 0.95, color, label, label_offset=(10, offset * 0.08)
            )
            prev = (close_count + 1, frame)

    def save_plot(self, path: Path | None = None) -> bool:
        self.draw_plot()
        return self.signal_tracker.save_signal_plot(path)

    def draw_plot(self) -> Axes:
        ax = self.signal_tracker.build_full_graph()
        self._draw_all_triggers(ax)
        return ax
