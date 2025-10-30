from __future__ import annotations

import cv2
import sys
import math
import queue
import logging
import threading
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg

from core.types.conf import RaceConf
from core.types.protocols import StreamTextProtocol

logging.getLogger("PIL.PngImagePlugin").setLevel(logging.WARNING)


class BaseVisTracker(StreamTextProtocol):
    """Optimized visualization tracker.

    - Uses FigureCanvasAgg and buffer_rgba to get frames efficiently.
    - Caches last rendered frame and only redraws when dirty.
    - Offloads video encoding to a background thread via AsyncVideoWriter.
    - Throttles cv2.imshow to reduce GUI overhead.

    Usage notes:
    - Call `update(frame)` with the current video frame (or data) regularly.
    - When you modify axes/plot content set `self.mark_dirty()` to force redraw.
    """

    def __init__(
        self,
        race_conf: RaceConf,
        left_layout: list[dict[str, int | list[int]]],
        right_layout: list[dict[str, int | list[int]]],
        width_ratios: tuple[int, int],
        fig_size: tuple[int, int] = (16, 9),
        show_stride: int = 1,
        writer_queue_size: int = 100,
    ):
        self.fig = plt.figure(figsize=fig_size)
        self.canvas: FigureCanvasAgg | None = None

        self.fps = race_conf.fps
        self.raceid = race_conf.race.raceid
        self.output_path = race_conf.stream_path
        self.logger = logging.getLogger(self.__class__.__name__)

        # frame state
        self.frame: np.ndarray | None = None
        self._last_bgr: np.ndarray | None = None
        self._dirty = True

        # video writer state
        self.video_writer: AsyncVideoWriter | None = None
        self.frame_size: tuple[int, int] | None = None
        self._writer_queue_size = writer_queue_size

        # axes
        self.left_axes: list[plt.Axes] = []
        self.right_axes: list[plt.Axes] = []

        left_layout, right_layout = self.balance_layout_heights(
            left_layout, right_layout
        )
        self.logger.debug("left_layout", left_layout)
        self.logger.debug("right_layout", right_layout)
        outer_gs = self.fig.add_gridspec(1, 2, width_ratios=width_ratios)
        # --- Build axes dynamically ---
        self.left_axes = self._build_axes(outer_gs[0, 0], left_layout)
        self.right_axes = self._build_axes(outer_gs[0, 1], right_layout)

        # display control
        self._frame_idx = 0
        self._show_stride = max(1, int(show_stride))

        # initialize
        self._post_init()

    @property
    def axes(self) -> list[plt.Axes]:
        # return flat list of axes for checks
        return [*self.left_axes, *self.right_axes]

    import math
    from functools import reduce

    @staticmethod
    def balance_layout_heights(left_layout, right_layout):
        """
        Scale both left and right layouts so their total heights match
        using integer arithmetic with LCM. Keeps relative row ratios
        within each side while ensuring all heights are integers.
        """
        left_total = sum(row["height"] for row in left_layout)
        right_total = sum(row["height"] for row in right_layout)

        if left_total == 0 or right_total == 0:
            raise ValueError("layout total height cannot be zero")

        # Find LCM of the two totals to use as common target
        def lcm(a, b):
            return abs(a * b) // math.gcd(a, b)

        target_total = lcm(left_total, right_total)

        # Calculate integer scaling factors
        left_scale = target_total // left_total
        right_scale = target_total // right_total

        # Scale layouts
        new_left = []
        for row in left_layout:
            new_height = row["height"] * left_scale
            new_left.append({**row, "height": new_height})

        new_right = []
        for row in right_layout:
            new_height = row["height"] * right_scale
            new_right.append({**row, "height": new_height})

        # Verify totals match (they should by LCM property)
        left_sum = sum(r["height"] for r in new_left)
        right_sum = sum(r["height"] for r in new_right)

        assert left_sum == right_sum == target_total, (
            f"LCM scaling failed: left={left_sum}, right={right_sum}, target={target_total}"
        )

        return new_left, new_right

    def _build_axes(self, parent_gs, layout: list[dict]) -> list[plt.Axes]:
        """Create subplots dynamically based on a layout specification."""
        axes = []
        h_ratios = [row["height"] for row in layout]
        gs = parent_gs.subgridspec(len(layout), 1, height_ratios=h_ratios)

        for i, row in enumerate(layout):
            cols = row["cols"]
            if len(cols) == 1:
                axes.append(self.fig.add_subplot(gs[i, 0]))
            else:
                sub_gs = gs[i, 0].subgridspec(1, len(cols), width_ratios=cols)
                for j in range(len(cols)):
                    axes.append(self.fig.add_subplot(sub_gs[0, j]))
        return axes

    def _post_init(self) -> None:
        plt.rcParams["font.family"] = "monospace"
        plt.rcParams["font.size"] = 7

        self.canvas = FigureCanvasAgg(self.fig)
        plt.close(self.fig)

        # Make left (text) axes less greedy
        for ax in self.left_axes:
            ax.set_aspect("auto")

        # Right axes for video/plots
        for ax in self.right_axes:
            ax.set_aspect("auto")
            ax.set_adjustable("box")
            ax.set_anchor("C")

        # Manual adjustment works better for uneven row counts
        self.fig.subplots_adjust(
            wspace=0.15,  # Space between left and right columns
            hspace=0.15,  # Space between rows (vertical)
            left=0.05,  # Left margin for text
            right=0.98,  # Right margin
            top=0.98,  # Top margin
            bottom=0.05,  # Bottom margin
        )

        self.logger.debug(f"left_axes total slots: {len(self.left_axes)}")
        self.logger.debug(f"right_axes total slots: {len(self.right_axes)}")

    # ---------------------- drawing helpers ----------------------
    def mark_dirty(self) -> None:
        """Mark that the figure needs to be re-rendered on next plot call."""
        self._dirty = True

    def fig_to_bgr(self, force_redraw: bool = False) -> np.ndarray:
        """Render the Matplotlib figure to a BGR OpenCV image.

        Uses the Agg canvas.buffer_rgba (fast path) and converts RGBA -> BGR.
        The result is cached and only recomputed when `self._dirty` is True or
        `force_redraw` is True.
        """
        if self.canvas is None:
            raise RuntimeError("Canvas not initialized")

        if self._last_bgr is not None and self._dirty is False and not force_redraw:
            return self._last_bgr

        # draw and get RGBA buffer
        self.canvas.draw()
        # buffer_rgba returns an array (height, width, 4)
        buf = np.asarray(self.canvas.buffer_rgba())
        # buf[..., :3] is RGB; convert to BGR for OpenCV
        rgb = buf[..., :3]
        bgr = rgb[..., ::-1].copy()

        # cache and reset dirty flag
        self._last_bgr = bgr
        self._dirty = False
        return bgr

    # ---------------------- public API ----------------------
    def update(self, frame: np.ndarray) -> None:
        """Receive a new frame (copy it) and mark as dirty if needed.

        This method is intended to be called by the parent loop whenever a new
        video frame arrives or any data that should be shown on the plot changes.
        """
        self.frame = np.array(frame, copy=True)
        # caller may draw overlays onto axes; assume they will call mark_dirty()
        # but be conservative: keep last plot if nothing changed

    def clear(self) -> None:
        for ax in self.left_axes:
            ax.clear()
        for ax in self.right_axes:
            ax.clear()
        self.mark_dirty()

    def _init_writer_if_needed(self, bgr_image: np.ndarray) -> None:
        if self.video_writer is not None:
            return
        height, width = bgr_image.shape[:2]
        self.frame_size = (width, height)
        self.output_path.mkdir(parents=True, exist_ok=True)
        output_path = str(self.output_path / f"{self.raceid}.mp4")
        self.video_writer = AsyncVideoWriter(
            output_path,
            self.fps,
            self.frame_size,
            max_queue=self._writer_queue_size,
            logger=self.logger,
        )

    def plot(
        self, save: bool = False, show: bool = True, force_redraw: bool = False
    ) -> None:
        """Render current figure and optionally save/show.

        - `save`: queue the frame for background encoding
        - `show`: display via cv2.imshow but throttled by `self._show_stride`
        - `force_redraw`: bypass cache and force figure redraw
        """
        if not self.axes:
            raise RuntimeError(
                "[VisTracker] No axes defined. Make sure to initialize left/right axes."
            )

        # get BGR image (cached when possible)
        bgr_image = self.fig_to_bgr(force_redraw=force_redraw)

        # initialize writer lazily when first saving
        if save:
            self._init_writer_if_needed(bgr_image)
            if self.video_writer:
                self.video_writer.write(bgr_image)

        # show but only every N-th frame
        if show:
            if self._frame_idx % self._show_stride == 0:
                window_name = f"race-{self.raceid}"
                try:
                    cv2.imshow(window_name, bgr_image)
                    key = cv2.waitKey(1) & 0xFF
                except Exception as e:
                    self.logger.warning(
                        "[VisTracker] Exception while showing window", exc_info=e
                    )
                    # on headless environment, imshow may fail
                    key = None
                if key == ord("q"):
                    self.logger.info(
                        "[VisTracker] Quit requested via visualization window"
                    )
                    self.close()
                    sys.exit(0)
                elif key == ord("p"):
                    self.logger.info(
                        "[VisTracker] Visualization paused. Press 'p' to resume."
                    )
                    while True:
                        key2 = cv2.waitKey(0) & 0xFF
                        if key2 == ord("p"):
                            break
            # increment frame counter regardless of whether we showed this frame
            self._frame_idx += 1

    def snapshot(self) -> np.ndarray:
        """Return latest rendered image as BGR (safely forcing a redraw).

        Useful when parent code needs the current visualization image for
        composite operations.
        """
        return self.fig_to_bgr(force_redraw=True)

    def close(self) -> None:
        # stop and close writer
        if self.video_writer:
            try:
                self.video_writer.close()
            except Exception as e:
                self.logger.exception(
                    "[VisTracker] error closing video writer", exc_info=e
                )
            self.video_writer = None
        # destroy CV windows
        try:
            cv2.destroyAllWindows()
        except Exception as e:
            self.logger.exception("[VisTracker] error destroying window", exc_info=e)
            pass


class AsyncVideoWriter:
    """Background video writer that accepts frames via a queue and writes them
    using OpenCV in a separate thread. If the queue is full frames will be
    dropped to avoid blocking the producer.
    """

    def __init__(
        self,
        path: str,
        fps: float,
        frame_size: tuple[int, int],
        logger: logging.Logger,
        max_queue: int = 100,
    ):
        self.fps = fps
        self.path = path
        self.logger = logger
        self.frame_size = frame_size
        self._q: queue.Queue[np.ndarray] = queue.Queue(maxsize=max_queue)
        self._stop = threading.Event()
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(
            self.path, fourcc, float(self.fps), self.frame_size
        )
        self._thread = threading.Thread(
            target=self._loop, name="AsyncVideoWriter", daemon=True
        )
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                frame = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            if frame is None:
                break
            try:
                self._writer.write(frame)
            except Exception as e:
                self.logger.exception("Exception while writing frame", exc_info=e)
        # flush remaining
        while True:
            try:
                frame = self._q.get_nowait()
            except queue.Empty:
                break
            if frame is None:
                break
            try:
                self._writer.write(frame)
            except Exception as e:
                self.logger.exception("Exception while flush remaining", exc_info=e)
        self._writer.release()

    def write(self, frame: np.ndarray) -> None:
        # Try to put without blocking; drop frame if queue full
        try:
            self._q.put_nowait(frame.copy())
        except queue.Full:
            self.logger.debug("[AsyncVideoWriter] Queue full")

    def close(self) -> None:
        self._stop.set()
        try:
            self._q.put_nowait(np.zeros(self.frame_size))
        except Exception:
            pass
        self._thread.join(timeout=5)
        if self._thread.is_alive():
            self.logger.warning("AsyncVideoWriter thread didn't exit cleanly")
