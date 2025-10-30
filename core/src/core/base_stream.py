import os
import sys
import json
import torch
import logging
import aiohttp
import asyncio
import argparse
from pathlib import Path
from dotenv import load_dotenv
from typing import Any, Literal

load_dotenv()

from .base_france_racing import BaseFranceRacing

from core.structures.modes import RunMode
from core.structures.models import RaceModel, RaceResultModel

from core.api import GraphQLClient, send_slack_alert
from core.types import RaceConf, RaceModelProtocol
from core.utils import (
    parse_course_distance,
    validate_file_path,
    default_video_path,
    SafeFrameFormatter,
)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Stream runner")

    # Positional arguments (always required)
    parser.add_argument("raceid", type=int, help="raceid")
    parser.add_argument("program", type=str, help="program")
    parser.add_argument("width", type=int, help="video width")
    parser.add_argument("height", type=int, help="video height")
    parser.add_argument("mode", type=int, help="processing mode")
    parser.add_argument("extra", help="extra parameters")

    # Optional keyword arguments
    parser.add_argument("--nh", type=int, default=10, help="number of horses")
    parser.add_argument("--gpu-index", type=int, default=-999, help="GPU index")
    parser.add_argument("--video-path", type=str, default=None, help="video file path")

    # Processing mode arguments
    parser.add_argument(
        "--mode",
        type=str,
        default=str(RunMode.DEFAULT),
        help=(
            "processing mode: "
            "0=live_force, 1=dynamic (default), 2=extracted_stream, 3=extracted_only"
        ),
    )

    parser.add_argument(
        "--debug",
        action="store_true",
        default=False,
        help="set debug mode",
    )

    parser.add_argument(
        "--only-extraction",
        action="store_true",
        default=False,
        help="only perform extraction",
    )

    # Save data parameters
    parser.add_argument(
        "--save-plot",
        action="store_true",
        default=False,
        help="save race trigger plot and graph",
    )
    parser.add_argument(
        "--save-grid", action="store_true", default=False, help="save grid data"
    )
    parser.add_argument(
        "--save-result",
        action="store_true",
        default=False,
        help="save processing results",
    )
    parser.add_argument(
        "--save-extraction",
        action="store_true",
        default=False,
        help="save extraction data",
    )

    # Visualization parameters
    parser.add_argument(
        "--vis", action="store_true", default=False, help="enable visualization"
    )
    parser.add_argument(
        "--save-vis",
        action="store_true",
        default=False,
        help="save visualization output",
    )
    parser.add_argument(
        "--vis-frame", type=int, default=2000, help="visualization start frame number"
    )
    parser.add_argument(
        "--vis-last-second", type=int, default=0, help="visualize last N seconds"
    )

    return parser.parse_args()


class WSClosedException(Exception):
    """Exception raised when WebSocket connection is closed."""

    pass


class InitializationError(Exception):
    """Exception raised when initialization fails."""

    pass


class BaseStream(RaceModelProtocol):
    """
    Base class for managing race stream extraction and configuration.

    This class handles:
    - Command line argument parsing
    - Race configuration setup
    - WebSocket communication for live events
    - Data extraction and upload
    - Cleanup and error handling
    """

    # WebSocket retry settings
    WS_RETRY_DELAY = 5
    WS_CANCEL_TIMEOUT = 5.0

    EVENT_STOP = "stop"
    EVENT_IMMINENT = "imminent"
    EVENT_NUMBER_OF_HORSES = "number-of-horses"

    def __init__(
        self,
        race_type: str,
        root_path: Path | None = None,
    ):
        self.app: BaseFranceRacing | None = None
        self.logger: logging.Logger | None = None
        self.root_path: Path = root_path if root_path else Path(os.getenv("PYTHONPATH"))

        try:
            self._setup_race_info(race_type)
            self._setup_paths()
            self._setup_logger()
            self._setup_resources()
            self._setup_configuration()
            self._validate_configuration()
            # self._initialize_data_structures()
            self.setup()

        except Exception as e:
            if self.logger:
                self.logger.error(f"Initialization failed: {e}", exc_info=True)
            raise InitializationError(f"Failed to initialize BaseStream: {e}") from e

        if not self.race_conf.triggers:
            self.logger.warning("No triggers to specified")
        if not self.race_conf.model_names:
            self.logger.warning("No models to use")

    def _setup_race_info(self, type: str) -> None:
        """Parse command line arguments."""
        self.argv = parse_args()
        self.is_debug = not self.argv.debug
        self.is_production = not self.argv.mode
        course, distance = parse_course_distance(self.argv.extra)
        self.only_extraction = self.argv.only_extraction and not self.is_production

        self.race = RaceModel(
            type=type,
            raceid=self.argv.raceid,
            program=self.argv.program,
            width=self.argv.width,
            height=self.argv.height,
            nh=self.argv.nh,
            course=course,
            distance=distance,
        )

    def _setup_paths(self) -> None:
        """Setup file system paths."""
        self.race_path = self.root_path / self.race.type
        self.result_path = (
            self.root_path / "results" / self.race.type / self.race.track_str
        )
        self.log_path = self.result_path / "logs"
        self.log_path.mkdir(parents=True, exist_ok=True)

    def _setup_logger(self) -> None:
        """Setup logging."""
        filename = Path(self.log_path) / f"{self.raceid}.log"
        logger = logging.getLogger()

        if logger.hasHandlers():
            logger.handlers.clear()

        logger.setLevel(
            logging.DEBUG if self.is_production or self.is_debug else logging.INFO
        )

        fmt = "%(asctime)s - %(levelname)s - %(name)s - FRAME: %(frame_prefix)s %(message)s"
        formatter = SafeFrameFormatter(
            fmt, frame_getter=lambda: getattr(self, "frame_index", 0)
        )

        # Console handler
        stdout_handler = logging.StreamHandler()
        stdout_handler.setLevel(logging.INFO)
        stdout_handler.setFormatter(formatter)
        logger.addHandler(stdout_handler)

        # File handler
        file_handler = logging.FileHandler(filename)
        file_handler.setLevel(logging.DEBUG if self.is_production else logging.INFO)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        self.logger = logger

    def _setup_resources(self) -> None:
        """Setup external resources and paths."""
        self.url = os.getenv("WS_URL")

        video_path = validate_file_path(
            path=self.argv.video_path, valid_suffixes=".mp4"
        )
        self.video_path = video_path or default_video_path(
            self.race.type,
            self.race.track_str,
            raceid=self.race.raceid,
        )

        self.extraction_path = Path(os.getenv("EXTRACTION_PATH")) / self.race.type

    def _setup_configuration(self) -> None:
        """Setup race configuration."""
        self.graphql_client = GraphQLClient(
            root_path=self.root_path, logger=self.logger
        )

        if self.is_production:
            self.race_conf = RaceConf.production_conf(
                race=self.race,
                root_path=self.root_path,
            )
        else:
            self.race_conf = RaceConf.simulation_conf(
                race=self.race,
                root_path=self.root_path,
                gpu_index=self.argv.gpu_index,
                run_mode=RunMode.from_any(self.argv.mode),
                only_extraction=self.argv.only_extraction,
                save_plot=self.argv.save_plot,
                save_grid=self.argv.save_grid,
                save_result=self.argv.save_result,
                save_extraction=self.argv.save_extraction,
                vis=self.argv.vis,
                save_vis=self.argv.save_vis,
                vis_frame=self.argv.vis_frame,
                vis_last_second=self.argv.vis_last_second,
                video_path=self.video_path,
                extraction_path=self.extraction_path,
            )

        if self.is_debug:
            self.race_conf.is_debug = True

    def _validate_configuration(self) -> None:
        """Validate configuration and log warnings."""
        if not self.race_conf.triggers:
            self.logger.warning("No triggers specified")
        if not self.race_conf.model_names:
            self.logger.warning("No models to use")

    def upload_race_info(self, data: RaceModel):
        return self.graphql_client.upsert_race(data)

    def upload_race_result(self, data: RaceResultModel) -> bool:
        return self.graphql_client.upsert_race_result(data)

    def send_slack_info(self, race_result: RaceResultModel):
        """Ultra-simple version with just the essentials."""
        try:
            threshold = 5
            race = race_result.race
            result = race_result.result
            triggers = result.triggers
            alert_mode: Literal["strong", "normal"] = "strong"

            race_info = f"Server: {result.server_index} | Frame: {result.frame}"
            trigger_info = ""

            if not triggers:
                title = f"❌{race.type} RACE {race.raceid} - NO TRIGGERS"
            else:
                earliest_trigger = max(triggers, key=lambda t: t.time)
                trigger_info = f"{earliest_trigger.type.upper()} | {earliest_trigger.property} | {earliest_trigger.frame} | {earliest_trigger.time}"

                # FIX: Use the same earliest_trigger for comparison
                if earliest_trigger.time < threshold:
                    title = f"⚠️ RACE {race.raceid} - LATE"
                else:
                    alert_mode = "normal"
                    title = f"✅ RACE {race.raceid} - COMPLETED"

            message = "\n".join([title, race_info, trigger_info])
            send_slack_alert(message, alert_type=alert_mode)

        except Exception as e:
            self.logger.exception(f"Failed to send slack alert: {e}")

    @property
    def get_imminent(self) -> bool:
        """Retrieve the number of horses from a file if it exists."""
        imminent_file = self.race_conf.signal_file("imminent")
        return imminent_file.is_file()

    def setup(self) -> None:
        """Setup logging and data loading."""
        self.logger.info(f"\nArguments received: {sys.argv}\n")

        if self.race_conf.is_production:
            self.logger.info(
                f"PRODUCTION MODE | SERVER INDEX: {self.race_conf.server_index}\n"
            )

        race = self.race_conf.race
        self.logger.info(f"RUN MODE: {str(self.race_conf.run_mode)}")
        self.logger.info(
            f"Race INFO - "
            f"NH: {race.nh} | "
            f"Course: {self.course} | "
            f"Distance: {self.distance}"
        )
        self.logger.info(
            f"SAVE MODE: ("
            f"vis: {self.race_conf.save_vis} | "
            f"grid: {self.race_conf.save_grid} | "
            f"plot: {self.race_conf.save_plot} | "
            f"result: {self.race_conf.save_result} | "
            f"extraction: {self.race_conf.save_extraction})\n"
        )

    def cleanup(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            self.logger.info(f"Free up GPU resource for race {self.race.raceid}")

    async def _handle_websocket_message(self, data: dict[str, Any]) -> None:
        """
        Handle incoming WebSocket messages.

        Args:
            data: Parsed JSON message data
        """
        event = data.get("event")

        if event == self.EVENT_NUMBER_OF_HORSES:
            await self._handle_number_of_horses(data)
        elif event == self.EVENT_STOP:
            await self._handle_stop_event(data)
        elif event == self.EVENT_IMMINENT:
            await self._handle_imminent_event(data)

    async def _handle_number_of_horses(self, data: dict[str, Any]) -> None:
        """Handle number of horses event."""
        event_data = data.get("data", {})
        program = event_data.get("program")
        raceno = event_data.get("race")

        if program != self.program or int(raceno) != self.raceno:
            return

        nh = int(event_data.get("number_of_horses", 0))
        self.logger.info(f"Number of horses received: {nh}")

        if self.app:
            self.app.set_nh(nh)

        # Write signal file on non-Windows systems
        if os.name != "nt":
            nh_file = self.race_conf.signal_file("nh")
            try:
                with open(nh_file, "w") as f:
                    f.write(str(nh))
            except Exception as e:
                self.logger.error(f"Failed to write NH signal file: {e}")

    async def _handle_stop_event(self, data: dict[str, Any]) -> None:
        """Handle stop event."""
        event_data = data.get("data", {})
        program = event_data.get("program")
        raceno = event_data.get("race")

        if program != self.program or int(raceno) != self.raceno:
            return

        self.logger.info("Stop signal received")
        if self.app:
            self.app.stop_signal = True

    async def _handle_imminent_event(self, data: dict[str, Any]) -> None:
        """Handle imminent event."""
        event_data = data.get("data", "")
        try:
            program, raceno = event_data.split("-")
        except ValueError:
            self.logger.error(f"Invalid imminent event data format: {event_data}")
            return

        if program != self.program or int(raceno) != self.raceno:
            return

        self.logger.info("Imminent signal received")
        if self.app:
            self.app.imminent = True

        # Write signal file on non-Windows systems
        if os.name != "nt":
            imminent_file = self.race_conf.signal_file("imminent")
            try:
                with open(imminent_file, "w") as f:
                    f.write("1")
            except Exception as e:
                self.logger.error(f"Failed to write imminent signal file: {e}")

    async def ws_listener(
        self,
    ):
        while True:
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.ws_connect(self.url) as ws:
                        # Subscribe to events
                        await ws.send_json(
                            {
                                "event": "subscribe",
                                "subscribe": [
                                    self.EVENT_NUMBER_OF_HORSES,
                                    self.EVENT_STOP,
                                    self.EVENT_IMMINENT,
                                ],
                            }
                        )
                        # Send initial request for number of horses
                        await ws.send_json(
                            {
                                "event": self.EVENT_NUMBER_OF_HORSES,
                                "program": self.program,
                                "raceno": self.raceno,
                            }
                        )
                        while True:
                            msg = await ws.receive()
                            if msg.type == aiohttp.WSMsgType.CLOSED:
                                raise WSClosedException("WebSocket connection closed")
                            elif msg.type == aiohttp.WSMsgType.TEXT:
                                try:
                                    data = json.loads(msg.data)
                                    await self._handle_websocket_message(data)
                                except json.JSONDecodeError as e:
                                    self.logger.error(
                                        f"Failed to parse WebSocket message: {e}"
                                    )
                                except Exception as e:
                                    self.logger.error(
                                        f"Error handling WebSocket message: {e}"
                                    )

            except WSClosedException:
                self.logger.warning(
                    f"WebSocket closed, retrying in {self.WS_RETRY_DELAY} seconds"
                )
                await asyncio.sleep(self.WS_RETRY_DELAY)
            except aiohttp.ClientConnectorError as e:
                self.logger.warning(
                    f"WebSocket connection error: {e}, retrying in {self.WS_RETRY_DELAY} seconds"
                )
                await asyncio.sleep(self.WS_RETRY_DELAY)
            except (asyncio.TimeoutError, aiohttp.WSServerHandshakeError) as e:
                self.logger.warning(
                    f"WebSocket timeout/handshake error: {e}, retrying in {self.WS_RETRY_DELAY} seconds"
                )
                await asyncio.sleep(self.WS_RETRY_DELAY)
            except Exception as e:
                self.logger.error(f"Unexpected WebSocket error: {e}", exc_info=True)
                await asyncio.sleep(self.WS_RETRY_DELAY)

    async def main(self) -> None:
        """
        Main execution method - your original logic with standardized error handling.
        """
        ws_task = None
        result_uploaded = False
        try:
            if self.app is None:
                self.logger.error(f"Application {self.app} not found")
                return

            self.app.imminent = self.get_imminent
            loop = asyncio.get_event_loop()
            model_task = loop.create_task(self.app.main())

            if self.race_conf.is_production:
                ws_task = loop.create_task(self.ws_listener())
                self.logger.info(ws_task)

            await model_task

            if self.race_conf.is_production and ws_task:
                ws_task.cancel()

            race_result = self.app.race_result
            if self.race_conf.should_save_extraction:
                self.app.model_manager.save_extractions()

            if self.race_conf.only_extraction:
                self.logger.info(f"[{self.raceid}] extraction completed")
                result_uploaded = True

            if self.race_conf.save_result:
                result_uploaded = self.upload_race_result(race_result)

        except Exception as e:
            self.logger.exception(f"Error in main loop: {e}")

        finally:
            try:
                # Cancel websocket task with timeout
                if self.race_conf.is_production and ws_task and not ws_task.done():
                    self.logger.info("Cancelling websocket task...")
                    ws_task.cancel()
                    try:
                        await asyncio.wait_for(ws_task, timeout=self.WS_CANCEL_TIMEOUT)
                    except (asyncio.CancelledError, asyncio.TimeoutError):
                        self.logger.info("WebSocket task cancelled")

                if self.is_production:
                    self.send_slack_info(self.app.race_result)

                # Critical cleanup - upload data if not already done
                if self.race_conf.save_result and not result_uploaded:
                    self.logger.info(
                        "Performing critical cleanup - uploading race data..."
                    )
                    if hasattr(self.app, "trigger_data") and self.app.race_result:
                        race_result = self.app.race_result
                        race_info = race_result.race

                        try:
                            self.upload_race_info(race_info)
                            self.logger.info(
                                "Race info uploaded successfully in cleanup"
                            )

                        except Exception as upload_error:
                            self.logger.error(
                                f"Failed to upload race info in cleanup: {upload_error}"
                            )

                    else:
                        self.logger.warning(
                            "No race result data available for cleanup upload"
                        )

                self.cleanup()

            except Exception as cleanup_error:
                # Log cleanup errors but don't raise them
                self.logger.error(f"Error during cleanup: {cleanup_error}")
