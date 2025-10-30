import os
import re
from typing import Any

import cv2
import sys
import time
import copy
import asyncio
import logging
import requests
import warnings
import numpy as np
from pathlib import Path

from core.structures.models import TriggerModel
from core.utils import format_dict_table, FramePrefixFormatter
from core.types.conf import RaceConf
from core.trackers import (
    BaseFrameTracker,
    BaseVisTracker,
    BaseOBJTracker,
    BaseSEQTracker,
)
from core.types.protocols import (
    TriggerProtocol,
    StreamTextProtocol,
    RaceModelProtocol,
)

TRIGGER_URL_TEMPLATE = os.environ.get("TRIGGER_URL_TEMPLATE_FR", "")

if not sys.warnoptions:
    warnings.simplefilter("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

logging.getLogger("matplotlib.font_manager").disabled = True


class BaseFranceRacing(RaceModelProtocol, StreamTextProtocol):
    """
    base class for the france racing detection pipeline.

    This class serves as a foundational configuration container for race parameters,
    model handling, visualization, and system flags used in downstream modules.

    Attributes:
        conf (RaceConf): The race configuration for this process.
        in_buffer (IO): Input stream buffer, defaults to standard input.
    """

    def __init__(
        self,
        conf: RaceConf,
        in_buffer=sys.stdin,
    ):
        self.conf = conf
        self.race = conf.race
        self.in_buffer = in_buffer
        self.model_manager = self.conf.model_manager

        self.trigger = TriggerModel(type=self.type)
        self.logger = logging.getLogger(self.__class__.__name__)
        self.logger.setLevel(logging.DEBUG)
        formatter = FramePrefixFormatter(
            "%(asctime)s - %(levelname)s - %(name)s - %(frame_prefix)s | %(message)s",
            frame_getter=lambda: self.frame_index,
        )
        for handler in self.logger.parent.handlers:
            handler.setFormatter(formatter)
        self.logger.propagate = True

        self.detection_times: list[float] = []
        self.stop_frame: int | None = None
        self.false_start = False

        # ─────────────────────────────────────────────────────────
        self.conf.output_path.mkdir(parents=True, exist_ok=True)
        self.race_result = self.conf.to_race_result_model()
        self.race = self.race_result.race
        self.result = self.race_result.result

        # =========================================================
        # Stream Parameters
        # =========================================================
        self.length: int = -999
        self.about_time_frame = 0

        self.imminent: bool = False
        self.stop_signal: bool = False
        self.restarted_stream = False

        self.frame_index: int = 0
        self.valid_trigger_frame_index: int = 0
        self.missframe_counter: int = 0
        self.frame: np.ndarray = self.zero_frame

        # =========================================================
        # Streamer/Tracker Params
        # =========================================================
        # Streamer
        self.vis_tracker: BaseVisTracker | None = None

        # Logo/Event tracker
        self.frame_tracker: BaseFrameTracker = BaseFrameTracker(race_conf=self.conf)

        self.obj_tracker: BaseOBJTracker = BaseOBJTracker(race_conf=self.conf)

        self.trigger_methods: list[TriggerProtocol] = []

        # fps monitor params
        self._last_frame_time = None
        self._frame_times = []
        self._max_samples = 30

    @property
    def nh(self):
        return self.race.nh

    @property
    def _is_valid_frame(self) -> bool:
        is_valid_sequence = (
            self.frame_index
            >= self.conf.skip_frame + self.model_manager.min_required_frame
        )

        is_valid_objects = self.obj_tracker.is_valid_objects
        is_valid_event = self.frame_tracker.check_event()
        is_valid_track = self.frame_tracker.check_track()

        return (
            is_valid_event and is_valid_track and is_valid_objects and is_valid_sequence
        )

    @property
    def _is_valid_trigger(self) -> bool:
        if self.frame_index < self.valid_trigger_frame_index:
            return False

        return not self.obj_tracker.is_invalid_detection

    @property
    def run_fps(self):
        if len(self._frame_times) < 2:
            return 0.0

        avg_frame_time = sum(self._frame_times) / len(self._frame_times)
        return round(1.0 / avg_frame_time, 1) if avg_frame_time > 0 else 0.0

    @property
    def is_triggered(self) -> bool:
        """
        Checks if the trigger is active.

        Returns:
            bool: True if there is at least one trigger in trigger_data2, False otherwise.
        """
        return bool(self.result.triggers)

    def _set_trigger_data(self, trigger: TriggerModel):
        trigger = copy.deepcopy(trigger)
        self.result.triggers.append(trigger)

    @staticmethod
    def should_wait(trigger: TriggerModel) -> bool:
        return False

    def _process_trigger(
        self,
        trigger: TriggerModel,
    ) -> bool:
        is_valid_trigger = self._is_valid_trigger
        should_wait = self.should_wait(trigger)
        if not is_valid_trigger or should_wait:
            self.logger.info(
                f"Trigger {trigger.property} is cancel. valid: {is_valid_trigger} | wait: {should_wait}"
            )
            return False

        self._set_first_trigger(trigger=trigger)

        seq_tracker = getattr(self, "seq_tracker", None)
        if seq_tracker and isinstance(seq_tracker, BaseSEQTracker):
            seq_tracker.add_trigger_signal(trigger=trigger)

        if not self.is_trigger_result_existed(trigger=trigger):
            self._set_trigger_data(trigger=trigger)
            self.logger.info(f"{trigger.type.upper()} TRIGGER")

            if self.conf.save_plot:
                self._save_trigger_frame(trigger=trigger)
                self._save_trigger_plot(trigger=trigger)

        return True

    def is_trigger_result_existed(
        self, trigger: TriggerModel, only_type: bool = False
    ) -> bool:
        """
        Checks if a trigger type exists.

        Args:
            trigger (Trigger): Trigger to check.
            only_type (bool, optional): If true, only the trigger type is checked.

        Returns:
            bool: True if trigger type exists, False otherwise.
        """
        if only_type:
            return any(trig.type == trigger.type for trig in self.result.triggers)
        else:
            return trigger in self.result.triggers

    def _set_first_trigger(self, trigger: TriggerModel):
        """
        Set the trigger type based on the trigger type.
        Args:
            trigger (Trigger): Trigger object.
        """
        if self.is_triggered:
            return

        self.trigger = copy.deepcopy(trigger)

    def _update_frame_timing(self):
        current_time = time.time()
        if self._last_frame_time is not None:
            frame_duration = current_time - self._last_frame_time
            self._frame_times.append(frame_duration)

            # Keep only recent samples
            if len(self._frame_times) > self._max_samples:
                self._frame_times.pop(0)
        self._last_frame_time = current_time

    def _set_up(self):
        """Initializes the stream processing environment. Handles the restart of the stream by checking for a specific log message. If detected, it resets the frame counter and sets a flag indicating a restarted stream."""
        log_file = self.conf.output_path / "logs" / f"{self.raceid}.log"
        if self.conf.is_production and Path(log_file).is_file():
            with open(log_file, "r") as f:
                lines = f.read()

            if "KILL ME" in lines:
                match = [
                    re.search(
                        r"frame:\s*(\d+)\s*\| SlowFPS Detector\s*:\s*([\d.]+)\s*KILL ME",
                        line,
                    )
                    for line in lines.split("\n")
                    if "KILL ME" in line
                ]
                frame_values = [float(m.group(1)) for m in match if m]

                if frame_values:
                    self.frame_index = int(max(frame_values))
                    self.restarted_stream = True
                    self.logger.info(
                        f"Detected stream restart: skipping to frame_counter: {self.frame_index}"
                    )
                else:
                    self.logger.info(
                        "Detected stream restart with invalid frame_counter, resetting frame_counter"
                    )
                    self.frame_index = 0

        # Initialization
        self.logger.info("Process started")

    def _check_imminent(self):
        """
        Determines the 'imminent' state based on frame count and pattern detection.
        """
        skip_frame = self.conf.skip_frame if not self.restarted_stream else 1000

        if not self.imminent and self.frame_index > skip_frame:
            self.logger.info(f"imminent force TRUE")
            self.imminent = True

        if self.conf.only_extraction:
            return

        self.frame_tracker.check_event(["false_start", "about"])

        if not self.imminent and self.frame_tracker.is_event_detected("about"):
            self.logger.info(f"about2start force TRUE")
            self.imminent = True

        if self.frame_tracker.is_event_detected("false"):
            self.clear_vote()
            self.false_start = True
            self.logger.info(f"false start TRUE")
        if (
            self.imminent
            or (
                not self.conf.is_live_gpu
                and (self.length - self.frame_index) / self.conf.fps
            )
            < 120
        ):
            self.about_time_frame += self.conf.frame_interval

    def clear_vote(self):
        self.obj_tracker.clear_votes()

    def _process_detections(self):
        model_manager = self.model_manager
        model_manager.process_obj_models(frame=self.frame, frame_index=self.frame_index)

        draw_objs = model_manager.main_model.dets

        model_manager.process_seq_models(
            frame=self.frame,
            frame_index=self.frame_index,
            frame_interval=self.conf.frame_interval,
            draw_objs=draw_objs,
        )
        if self.conf.should_save_extraction:
            model_manager.save_all_dets_record()

        return model_manager.all_detected

    def _save_trigger_frame(self, trigger: TriggerModel):
        path = self.conf.plot_path / f"{self.raceid}_{trigger.plot_name()}_frame.png"
        snapshot = self.frame.copy()
        cv2.putText(
            snapshot,
            str(self.frame_index),
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
        )
        cv2.imwrite(str(path), snapshot)
        self.logger.info(f"Saving trigger image: {str(path)}")

    def _save_trigger_plot(self, trigger: TriggerModel):
        self._update_graph_axes()
        path = self.conf.plot_path / f"{self.raceid}_{trigger.plot_name()}_plot.png"
        cv2.imwrite(str(path), self.vis_tracker.snapshot())
        self.logger.info(f"Saving trigger graph: {str(path)}")

    def _rest_value(self):
        """Resets the rest value of the detections. Reset the start time every 60 frames."""
        self.obj_tracker.reset_values()

    def set_nh(self, nh: int | None = None):
        """Sets the NH value based on the race type."""
        if nh is not None:
            self.race.nh = nh
        self.conf.set_nh(frame_index=self.frame_index)

    def _should_skip_frame(self, model_load_time: float) -> bool:
        """Determines whether a frame should be skipped based on model load time and frame interval.

        Args:
            model_load_time (float): Time taken to load the models.
        """
        if self.frame_index % self.conf.frame_interval != 0:
            return True
        if self.frame_index <= round(model_load_time * 1.5) * self.conf.fps:
            return True
        return False

    def _check_frame(self):
        """
        Checks the current frame data in a few conditions. (e.g., foggy, blank, end)
        """
        self.frame_tracker.check_frame()
        if self.about_time_frame < 200:
            self.clear_vote()

    def _log_frame_info(self, interval: int = 50):
        """Log frame information every interval frames.

        Args:
            interval (int, optional): Interval at which to log frame information. Defaults to 50.
        """
        if self.frame_index % interval == 0 and self.imminent:
            self.logger.info(f"RUN FPS: {self.run_fps}")

    def _send_restart(self, issue: str):
        """Send a restart request to the server.

        Args:
            issue (str): Description of the issue. E.g., "Preload Failed", "Allocation Issue"
        """
        self.logger.warning(f"Model load failed: {issue}")
        if self.conf.only_extraction or not self.conf.is_production:
            return
        requests.get(
            TRIGGER_URL_TEMPLATE.split("trigger")[0] + "broadcast",
            params={
                "event": "restart",
                "message": f"{self.program}-{self.raceno}",
            },
        )

    # async functions
    async def _iter_frames(self):
        """
        Asynchronously read frames (either from ffmpeg pipe or skip mode) and yield frame status.

        - Supports `skip_ffmpeg` for offline mode.
        - Stops naturally when ffmpeg/pipe closes (no data from buffer).
        - Handles stop_signal, miss-frame triggers, and imminent-trigger conditions.
        """

        max_failures = 30

        while True:
            await asyncio.sleep(0.001)
            self.frame_index += 1

            # --- handle stop signal ---
            if self.stop_signal:
                self.stop_frame = self.frame_index
                self.result.frame = self.frame_index
                self.logger.info("SAVE LAST FRAME")
                cv2.imwrite(
                    f"{self.conf.output_path}/{self.raceid}_{int(self.frame_index):08d}_last.jpg",
                    self.frame,
                )
                yield False
                return

            # --- no ffmpeg ---
            if not self.conf.run_mode.is_streamed:
                if self.frame_index < self.result.frame:
                    # No need to read from buffer, just simulate empty frame logic
                    self.frame = self.zero_frame
                    yield True
                else:
                    self.frame_index = self.result.frame
                    self.logger.info(f"Stream stopped at frame {int(self.frame_index)}")
                    self.stop_frame = self.frame_index
                    yield False
                    return
                continue
            raw_img = self.in_buffer.buffer.read(self.height * self.width * 3)

            # --- no frame / stream empty ---
            if not raw_img:
                self.missframe_counter += 1
                self.frame = self.zero_frame

                if self.missframe_counter == 1:
                    self.logger.info(f"Stream stopped at frame {int(self.frame_index)}")
                    self.stop_frame = self.frame_index
                    self.result.frame = self.frame_index

                if self.conf.only_extraction:
                    yield False
                    continue

                if (
                    self.missframe_counter > max_failures
                    and self.imminent
                    and not self.is_triggered
                ):
                    self.trigger.property = (
                        "Miss Frame"
                        + self.frame_tracker.property_suffix()
                        + str(self.conf.server_index)
                    )
                    self.logger.warning("miss frame triggered")
                    await self._send_trigger()
                    yield False
                    return  # ✅ stop after sending miss trigger

                yield False

                if self.missframe_counter > max_failures * 3:
                    self.logger.info("Stream ended — no more frames")
                    yield False
                    return
                continue

            # --- decode frame ---
            self.missframe_counter = 0
            self.frame = (
                np.frombuffer(raw_img, dtype="uint8").reshape(self.frame_shape)
                if self.conf.run_mode.is_streamed
                else self.zero_frame
            )

            if (
                self.frame is None
                or not isinstance(self.frame, np.ndarray)
                or self.frame.shape != self.frame_shape
                or self.frame.size == 0
            ):
                self.logger.warning(
                    f"[Corrupt Frame] Frame {self.frame_index} is malformed."
                )
                self.frame = self.zero_frame
                yield False
                continue

            yield True

    async def _send_trigger(self):
        await self._send_event_trigger(
            event_type="trigger", property=self.trigger.property
        )

    async def _send_false_start(self):
        await self._send_event_trigger(event_type="false_start")

    async def _send_event_trigger(
        self, event_type: str = "trigger", property: str | None = None
    ):
        if self.conf.is_production and not self.conf.is_debug:
            try:
                extra_info = self.frame_tracker.property_suffix() + str(
                    self.conf.server_index
                )
                before = False  # Set dynamically if needed

                # Set property string if provided (for "trigger" events)
                property_str = f"&property={property + extra_info}" if property else ""

                # Replace 'trigger' in URL template if needed
                url = (
                    TRIGGER_URL_TEMPLATE.format(
                        program=self.program,
                        raceno=self.raceno,
                        before="&before=1" if before else "",
                    ).replace("trigger", event_type)
                    + property_str
                )

                self.logger.info(f"Sending {event_type}: {url}")
                loop = asyncio.get_event_loop()
                response = await loop.run_in_executor(None, requests.get, url)
                self.logger.info(f"{event_type.capitalize()} response: {response}")
            except Exception as e:
                self.logger.error(f"{event_type.capitalize()} exception: {e}")

        elif self.conf.is_production:
            self.logger.info(f"DEBUG mode on, send trigger disabled")
        else:
            self.logger.info(f"NOT PRODUCTION, send trigger disabled")

    async def main(self):
        # Local variables --------------------------------------
        slow_fps: float = 0
        send_trigger = False
        start_time: float = time.time()
        self._set_up()
        model_manager = self.conf.model_manager
        model_loaded_time = model_manager.load_time if model_manager else 0

        if self.conf.is_live_gpu and not model_manager.is_all_loaded:
            self._send_restart(issue="GPU Preload Failed")
            return False
        try:
            async for ret in self._iter_frames():
                if not self.conf.only_extraction:
                    self.frame_tracker.update(frame=self.frame)

                    # Set nh based on frame count and not imminent
                    if self.frame_index % 50 == 0 and not self.imminent:
                        self.set_nh()

                # Log frame information every 50 frames
                self._update_frame_timing()
                self._log_frame_info()

                # Skip frames based on model load time and frame interval
                if self._should_skip_frame(model_load_time=model_loaded_time):
                    # self.logger.info(f"Frame {self.current_frame} skipped")
                    continue

                self._pre_imminent_process()

                if not ret:
                    if self.conf.only_extraction:
                        self.logger.info(f"Frame {self.frame_index} failed")
                    if self.false_start:
                        self.logger.warning("False Start")
                        await self._send_false_start()
                    break

                self._check_imminent()

                if not self.imminent:
                    continue

                detected = self._process_detections()
                if not detected:
                    self._send_restart(issue="GPU Allocation Issue")
                    break

                if self.conf.only_extraction:
                    self._rest_value()
                    continue

                self._handle_detections()

                if self._is_slow_fps_detected(fps=slow_fps):
                    break

                if not self._is_valid_frame:
                    self._handle_video()
                    self._rest_value()
                    continue

                self._check_frame()

                self._handle_triggers()
                if not send_trigger and self.is_triggered:
                    send_trigger = True
                    await self._send_trigger()

                self._handle_video()
                self._rest_value()

            if not self.conf.only_extraction:
                data = self.end_process(start_time)
                self.logger.info(format_dict_table(data, title="plots and graphs"))
                self.logger.info(self.race_result)
            return True
        except:
            self.logger.error("Unhandled exception", exc_info=True)
            raise

    def _pre_imminent_process(self):
        pass

    def _handle_detections(self):
        """
        This method is called after all models processed the detection ('self_.process_detections()').
        Make sure all output of models outputs was passed to each corresponding tracker.
        """
        self.logger.warning("handle detections is not defined in child class yet")
        pass

    def _handle_triggers(self):
        """
        This method is called after 'self._handle_detections()' is called. The function will loop through all the triggers and check if any trigger signal, if yes, it will proceed 'self._trigger_process()'.
        """
        try:
            for trigger_method in self.trigger_methods:
                trigger_method.process()
                trigger = trigger_method.trigger
                if trigger.status:
                    if not self._process_trigger(trigger):
                        trigger_method.cancel()

            if self.frame_tracker.is_started():
                self._process_trigger(
                    TriggerModel(
                        type="frame", property="M detected", frame=self.frame_index
                    )
                )
        except Exception as e:
            self.logger.error(f"Unhandled exception: {e}")

    def end_process(self, start_time: float) -> dict:
        data = {}
        try:
            if track_data := self.frame_tracker.track_stats.intervals:
                self.result.extra_info["tracks"] = track_data
            if event_data := self.frame_tracker.event_stats.intervals:
                self.result.extra_info["events"] = event_data

            if self.conf.save_plot:
                # add signal graph if seq_tracker is existing
                path = self.conf.graph_path / f"{self.raceid}_signal_graph.png"
                if (
                    (tracker := getattr(self, "seq_tracker", None))
                    and isinstance(tracker, BaseSEQTracker)
                    and tracker.save_plot(path=path)
                ):
                    data["signal graph"] = path.as_uri()

                if self.conf.vis or self.conf.save_vis:
                    self.vis_tracker.close()
                    path = self.conf.stream_path / f"{self.raceid}.mp4"
                    data["stream"] = path.as_uri()

                if self.is_triggered:
                    trigger_property = (
                        self.trigger.property.strip().lower().replace(" ", "_")
                    )
                    path = (
                        self.conf.plot_path
                        / f"{self.raceid}_{trigger_property}_plot.png"
                    )
                    data["trigger plot"] = path.as_uri()

            if self.conf.save_grid:
                data["grid save path"] = self.model_manager.grid_save_path
        except Exception as e:
            self.logger.error(f"Unhandled exception: {e}", exc_info=True)
        data["total time"] = f"{time.time() - start_time:.2f} seconds"
        if self.detection_times:
            avg_time = sum(self.detection_times) / len(
                self.detection_times
            )  # seconds per detection
            avg_fps = 1 / avg_time  # detections per second
            data["avg detection fps"] = f"{avg_fps:.2f} detection per second"
        return data

    def _update_graph_axes(self):
        self.vis_tracker.clear()
        self.vis_tracker.update(frame=self.frame)
        self.write(ax=self.vis_tracker.left_axes[0])
        self.obj_tracker.write(
            ax=self.vis_tracker.left_axes[1], text=str(self.obj_tracker.bbox_stats)
        )
        self.obj_tracker.write(
            ax=self.vis_tracker.left_axes[2], text=str(self.obj_tracker.turning_stats)
        )
        self.obj_tracker.write(
            ax=self.vis_tracker.left_axes[3], text=self.obj_tracker.left_text()
        )
        self.obj_tracker.write(
            ax=self.vis_tracker.left_axes[4], text=self.obj_tracker.right_text()
        )
        self.obj_tracker.draw(ax=self.vis_tracker.right_axes[0], frame=self.frame)

    def _handle_video(self):
        if self.frame_index > self.conf.vis_frame and (
            self.conf.vis or self.conf.save_vis
        ):
            self._update_graph_axes()
            self.vis_tracker.plot(save=self.conf.save_vis, show=self.conf.vis)

    def _is_slow_fps_detected(self, fps: float) -> bool:
        """
        Calculates the current FPS and updates the slow_fps variable based on the threshold.
        Args:
            fps (float): The current value of the slow_fps variable.
        Returns:
            bool: True if the FPS is within the threshold, False otherwise.
        """
        if not self.conf.is_production:
            return False

        if self.frame_index % 60 != 0:
            return False

        if self.run_fps < 15:
            fps += 1
            self.logger.info(f"SlowFPS Detector : {fps}")
        else:
            fps = max(0.0, fps - 0.5)

        if fps >= 5 and not self.imminent:
            issue = f"frame: {self.frame_index} \t| SlowFPS Detector : {fps} KILL ME"
            self._send_restart(issue=issue)
            return True
        return False

    @property
    def text(self) -> str | list[tuple[str, Any]]:
        lines = [
            ("frame", self.frame_index),
            ("raceid", self.raceid),
            ("nh | course | distance", f"{self.nh} {self.course} {self.distance}"),
            ("mode", self.conf.trigger_mode.name),
            ("is_foggy", self.frame_tracker.is_foggy),
            ("is_blanked", self.frame_tracker.is_blanked),
            ("is_valid_frame", self._is_valid_frame),
            ("is_valid_trigger", self._is_valid_trigger),
        ]
        return lines
