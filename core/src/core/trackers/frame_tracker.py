import cv2
import logging
import numpy as np
from pathlib import Path
from collections import deque

from core.utils import MatchText, Foggy, load_config_yaml, isblank, detect_pattern
from core.structures import TriggerMode, BoundingBox, IntervalStats

from core.types.conf import RaceConf
from core.types.protocols import RaceModelProtocol


class BaseFrameTracker(RaceModelProtocol):
    def __init__(
        self,
        race_conf: RaceConf,
        foggy_threshold: int = 10,
        blanked_threshold: int = 10,
        assets_path: str | Path = None,
        config_path: str | Path = None,
    ):
        self.race_conf = race_conf
        self.race = race_conf.race
        self.foggy_threshold = foggy_threshold
        self.blanked_threshold = blanked_threshold

        assets_path = assets_path or self.race_conf.root_path / "assets" / self.type
        config_path = config_path or self.race_conf.root_path / "conf"
        # Load Config =============================================================
        config = load_config_yaml(config_path, filename="logo")

        self.available_events = config.get("COMMON_EVENT_LOGO", []) + config.get(
            f"{self.type}_LOGO", []
        )

        file_names = config["FILE_NAMES"]
        events_roi_dict = config["EVENT_ROI"]
        track_roi_dict = config["TRACK_ROI"]

        self.event_bbs = {k: BoundingBox(**v) for k, v in events_roi_dict.items()}
        self.track_bb = BoundingBox(**track_roi_dict)

        self.frame_index: int = 0
        self.frame_delta: int = 100
        self.force_check_track_true: bool = False
        self.next_valid_frame_index: int = 0
        self.frame: np.ndarray = self.zero_frame
        self.frame_interval: int = self.race_conf.frame_interval
        self.logger = logging.getLogger(self.__class__.__name__)

        # Visibility Check ========================================================
        # Blank Check
        self.blank_counter = 0
        self.blank_frame_queue = deque([False] * 200, maxlen=200)

        # Foggy Check
        self.foggy_counter = 0
        self.foggy = Foggy(length=90)

        # Track Logo Check ========================================================
        self._track_logo_id: int = -1
        self._track_logo_text: str = ""
        self._last_logged_track: str | None = None
        self._track_logo_ref: np.ndarray | None = None  # reference frame for template

        self.track_stats = IntervalStats(
            type="tracks", frame_interval=self.race_conf.frame_interval
        )
        self.event_stats = IntervalStats(
            type="events", frame_interval=self.race_conf.frame_interval
        )
        self.frame_stats = IntervalStats(
            type="frames", frame_interval=self.race_conf.frame_interval
        )

        if not self.is_live:
            try:
                data = load_config_yaml(config_path, "interval")
                extra_info = data.get(self.race_conf.race.raceid, {})
                self.track_stats.load(extra_info)
                self.event_stats.load(extra_info)
                self.frame_stats.load(extra_info)
            except FileNotFoundError:
                self.logger.warning("race_extra_info.yaml is missing")
            except Exception as e:
                self.logger.warning(f"Failed to preload race extra info: {e}")

            self.logger.debug(self.track_stats.intervals)
            self.logger.debug(self.event_stats.intervals)
            self.logger.debug(self.frame_stats.intervals)
            return

        # OCR for Track Match =====================================================
        track_map = load_config_yaml(path=config_path, filename="track_map")

        self.match_text = MatchText(
            track_map, use_gpu=race_conf.model_manager.is_gpu_available
        )

        # Event Logo Template Match ===============================================
        if assets_path is None:
            self.assets_path = race_conf.root_path / "assets" / self.type
        else:
            self.assets_path = Path(assets_path)

        # Event Logo Check
        event_logo_path = Path(self.assets_path) / "EventLogo"

        self.patterns = {}
        for key in self.available_events:
            filename = file_names.get(key)
            if not filename:
                self.logger.error(f"[Pattern Load] Missing filename for event: {key}")
                continue

            img_path = event_logo_path / filename
            if not img_path.exists():
                self.logger.error(
                    f"[Pattern Load] Missing image file for event '{key}': {img_path}"
                )
                continue

            pattern = cv2.imread(str(img_path), 0)
            if pattern is None:
                self.logger.error(
                    f"[Pattern Load] Failed to read image for event '{key}': {img_path}"
                )
                continue

            self.patterns[key] = pattern

        # Optional: log summary
        if not self.patterns:
            self.logger.warning("⚠ No valid event logo patterns loaded!")

    @property
    def is_live(self):
        return self.race_conf.run_mode.is_live

    @property
    def gray(self):
        """Returns the grayscale frame."""
        return cv2.cvtColor(self.frame, cv2.COLOR_BGR2GRAY)

    @property
    def is_foggy(self) -> bool:
        if self.is_live:
            return self.foggy_counter >= self.foggy_threshold
        return self.frame_stats.is_within_frame("foggy", self.frame_index)

    @property
    def is_blanked(self) -> bool:
        if self.is_live:
            return self.frame_stats.is_within_frame("blanked", self.frame_index)
        return self.count_last_blank >= self.blanked_threshold

    @property
    def is_track_match(self) -> bool:
        """Returns True if the track match is valid."""
        return self.track == self._track_logo_id

    @property
    def count_last_blank(self) -> int:
        """Count how many last consecutive frames are blank."""
        count = 0
        for flag in reversed(self.blank_frame_queue):
            if flag:
                count += 1
            else:
                break
        return count

    def _track_logo_frame(
        self, processing: bool = True, reshape_bb: BoundingBox | None = None
    ) -> np.ndarray:
        h, w = self.gray.shape[:2]
        track_roi_bb = self.track_bb.clamp(width=w, height=h)

        if not track_roi_bb.is_valid:
            self.logger.warning("ROI frame too small")
            return np.zeros((1, 1), dtype=self.gray.dtype)

        track_logo = self.gray[track_roi_bb.roi]
        if processing:
            track_logo = self.upscale_denoise_processing(track_logo)
        if reshape_bb:
            track_logo = track_logo[
                reshape_bb.ymin : reshape_bb.ymax, reshape_bb.xmin : reshape_bb.xmax
            ]

        return track_logo

    def property_suffix(self) -> str:
        """Logs extra trigger information."""
        extra_info = ""
        extra_info += "V" if self.is_foggy else ""
        extra_info += "B" if self.is_blanked else ""
        extra_info += "T" if not self.is_track_match else ""
        return extra_info

    def update(self, frame: np.ndarray):
        """Updates the current frame."""
        self.frame_index += 1
        self.frame = frame

    def _update_track_logo_ref(self):
        """Run OCR once and store as reference"""
        self._track_logo_text, self._track_logo_id, _ = self.match_text.match(
            self._track_logo_frame()
        )
        self._track_logo_ref = self._track_logo_frame()

    def check_track(self):
        # --- First time: run OCR ---
        if not self.is_live:
            self.track_stats.record(frame_index=self.frame_index)
            tracks = (
                self.track_stats.get_active_keys(frame_index=self.frame_index) or []
            )

            if tracks:
                t = tracks[0]
                self._track_logo_text = str(t)
                self._track_logo_id = int(t) if str(t).isdigit() else -1
            else:
                self._track_logo_text = ""
                self._track_logo_id = -1
        else:
            if self._track_logo_ref is None:
                self._update_track_logo_ref()
                self.logger.info(
                    f"Initial OCR -> {self._track_logo_text} | id: {self._track_logo_id}"
                )
            else:
                # --- Safety: check dimensions before template match ---
                bb = self.match_text.bb
                current_track_focus = self._track_logo_frame(
                    reshape_bb=bb if bb else None
                )
                ocr_track_focus = self._track_logo_ref
                if bb:
                    ocr_track_focus = ocr_track_focus[
                        bb.ymin : bb.ymax, bb.xmin : bb.xmax
                    ]

                if (
                    ocr_track_focus.shape[0] < current_track_focus.shape[0]
                    or ocr_track_focus.shape[1] < current_track_focus.shape[1]
                ):
                    self.logger.warning(
                        "ROI smaller than reference, skipping template match"
                    )
                    return False

                # --- Compare with reference using template matching ---
                res = cv2.matchTemplate(
                    current_track_focus, ocr_track_focus, cv2.TM_CCOEFF_NORMED
                )
                score = res.max()

                if score < 0.9:
                    # Logo has changed -> rerun OCR
                    self._update_track_logo_ref()
                    self.logger.info(
                        f"Track Logo changed {score} -> OCR: {self._track_logo_text} | id: {self._track_logo_id}"
                    )

        # If first detection for this event
        if self._track_logo_id == -1:
            key = self._track_logo_text
        else:
            key = str(self._track_logo_id)
        self.track_stats.record(frame_index=self.frame_index, key=key)

        # Logging (only when change)
        if self._track_logo_id != self._last_logged_track:
            status = (
                "Track match"
                if self._track_logo_id == self.track
                else "Unknown logo"
                if self._track_logo_id == -1
                else "Track not match"
            )
            self.logger.info(
                f"track: {self.track} | detected_info: ({self._track_logo_id} | {self._track_logo_text}) | {status}"
            )
            self._last_logged_track = self._track_logo_id

        duration = self.track_stats.get_latest_interval_duration(
            key=key,
            fps=self.race_conf.fps,
            frame_index=self.frame_index,
        )

        if (
            duration
            and duration >= 160
            and not self.force_check_track_true
            and not self.is_track_match
        ):
            self.logger.info("Track mismatch longer than 160 seconds, skipping")
            self.force_check_track_true = True

        # --- Return validity ---
        return (
            self._track_logo_id == self.track
            or self._track_logo_id == -1
            or self.force_check_track_true
        )

    def check_event(self, event_name: str | list[str] | None = None) -> bool:
        """Check if trigger is valid (no replay, enquiry, or course logo present)."""
        events = (
            event_name
            if isinstance(event_name, list)
            else [event_name]
            if event_name
            else self.available_events
        )

        for event in events:
            if event not in self.available_events:
                self.logger.warning(
                    f"event '{event}' is not in available_patterns, skipping."
                )
                continue

            try:
                detected = False
                if not self.is_live:
                    self.event_stats.record(frame_index=self.frame_index)
                    detected = self.event_stats.is_within_frame(
                        frame_index=self.frame_index, key=event
                    )

                elif self.detect_event_logo(event):
                    detected = True
                    self.event_stats.record(frame_index=self.frame_index, key=event)

                if detected:
                    self.next_valid_frame_index = self.frame_index + self.frame_delta
                    self.logger.info(
                        f"{event} detected, skip for trigger until {self.next_valid_frame_index}"
                    )

            except Exception as e:
                self.logger.warning(f"failed to check {event} event: {e}")

        return self.frame_index > self.next_valid_frame_index

    def check_frame(self):
        if self.race_conf.only_extraction:
            return

        if self.is_live:
            self.check_foggy()
            self.check_blank()
        else:
            self.frame_stats.record(self.frame_index)

        if self.is_foggy:
            self.frame_stats.record(frame_index=self.frame_index, key="foggy")
            self.race_conf.trigger_mode = TriggerMode.EXTREME

        if self.is_blanked:
            self.frame_stats.record(frame_index=self.frame_index, key="blanked")

    def check_foggy(self):
        """Checks if the frame is foggy.
        Returns:
            bool: True if the frame is foggy, False otherwise.
        """
        fog_level, _, _ = self.foggy.run(self.gray)
        if fog_level != 0:
            self.foggy_counter = min(self.foggy_counter + fog_level, 15)
        else:
            self.foggy_counter = max(self.foggy_counter - 0.5, 0)
        if self.foggy_counter >= self.foggy_threshold:
            self.logger.warning("Low Visibility")

    def check_blank(self):
        """Checks if the frame is blank.
        Returns:
            bool: True if the frame is blank, False otherwise.
        """
        is_blank = isblank(self.gray)
        self.blank_frame_queue.append(is_blank)
        if self.count_last_blank > 10:
            self.logger.warning("consecutive blank frames")

    @staticmethod
    def upscale_denoise_processing(img: np.ndarray) -> np.ndarray:
        """
        Enhance a low-resolution text image for OCR.

        Parameters
        ----------
        img : np.ndarray
            Input image (BGR or grayscale).

        Returns
        -------
        np.ndarray
            Preprocessed image ready for OCR (grayscale binary).
        """
        img = img.copy()

        # --- 1. Upscale ---
        img = cv2.resize(img, None, fx=25, fy=25, interpolation=cv2.INTER_CUBIC)
        # --- 2. Convert to grayscale ---

        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img

        gray = cv2.medianBlur(gray, 3)
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])

        sharp = cv2.filter2D(gray, -1, kernel)
        return sharp

    def detect_event_logo(self, event_name: str) -> bool:
        """Detects a specific pattern in the frame.
        Args:
            event_name (str): The name of the pattern to detect. [`end`, `false_start`, `replay`, `enquiry`, `course`, `about`].
        Returns:
            bool: True if the pattern is detected, False otherwise.
        """
        if event_name not in self.available_events:
            logging.error(f"Pattern '{event_name}' is not available.")
            return False
        return detect_pattern(
            self.gray, self.patterns[event_name], self.event_bbs[event_name].roi
        )

    def is_event_detected(self, event_name: str) -> bool:
        is_within_frame = self.event_stats.is_within_frame(
            key=event_name, frame_index=self.frame_index
        )
        return is_within_frame

    def is_started(self):
        return self.is_event_detected("end")
