import os
import re
import ast
import cv2
import time
import yaml
import torch
import shutil
import logging
import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path

from ultralytics import YOLO
from dotenv import load_dotenv
from typing import TypeVar, Any
from collections import defaultdict
from functools import lru_cache, cached_property

from ..utils import load_config_yaml, list_dict_table, crop_black_bars

from ..structures import RunMode
from ..structures.stats import SeqModelConf
from ..structures.functions import draw_boxes_for_seq
from ..structures.detections import (
    DetectionResult,
    BaseDetection,
    ObjectDetection,
    SequenceDetection,
    BoundingBox,
)

load_dotenv()


class YOLOModel:
    name: str
    model_path: Path
    extraction_file_path: Path | None = None
    fps: float = 25
    frame_interval: int = 5
    gpu_index: int = -999
    base_memory: int = 500

    model: YOLO | None = None
    df: pd.DataFrame | None = None
    indexed_df: pd.DataFrame | None = None
    dets: list[ObjectDetection | SequenceDetection]
    cumulative_dets: list[BaseDetection] | None = None
    seq_config: SeqModelConf | None = None
    seq_buffer: list[np.ndarray] | None = None

    is_loaded: bool = False
    load_time: float = 0

    classes: list[str] = []
    class_mapping: dict[int, str] = []
    class_resource: str = ""
    error_message: list[str] = []
    logger: logging.Logger = logging.getLogger(__name__)
    use_extracted_data: bool = False

    def __init__(
        self,
        name: str,
        model_path: Path,
        extraction_file_path: Path | None = None,
        fps: float = 25,
        frame_interval: int = 5,
        gpu_index: int = -999,
        base_memory: int = 500,
    ):
        self.name = name
        self.model_path = model_path
        self.extraction_file_path = extraction_file_path
        self.gpu_index = gpu_index
        self.base_memory = base_memory
        self.logger = logging.getLogger(f"{self.__class__.__name__}.{name}")
        self.cumulative_dets = []
        self.seq_config = SeqModelConf(
            model_name=name, fps=fps, frame_interval=frame_interval
        )
        self.seq_buffer: list[np.ndarray] = []
        self.use_extracted_data = False

    @property
    def is_extraction_file_valid(self) -> bool:
        return (
            self.extraction_file_path is not None
            and isinstance(self.extraction_file_path, Path)
            and self.extraction_file_path.suffix.lower() == ".csv"
            and self.extraction_file_path.exists()
        )

    @property
    def is_extracted_data_valid(self) -> bool:
        return self.df and isinstance(self.df, pd.DataFrame) and not self.df.empty

    @cached_property
    def is_main(self):
        return self.is_object and not self.is_auxiliary

    @cached_property
    def is_object(self) -> bool:
        return "OBJ" in self.name

    @cached_property
    def is_auxiliary(self) -> bool:
        return "AUX" in self.name

    @cached_property
    def is_sequence(self) -> bool:
        return "SEQ" in self.name

    @cached_property
    def is_drone(self) -> bool:
        return "DRONE" in self.name

    @cached_property
    def pt_file(self, filename: str = "best") -> Path | None:
        if self.model_path and self.model_path.exists():
            file = self.model_path / "weights" / f"{filename}.pt"
            if file.is_file():
                return file
        return None

    @property
    def is_folder_exist(self) -> bool:
        return self.model_path.is_dir()

    def to_dict(self) -> dict[str, Any]:
        """Convert ModelInfo to a flat dict for table printing."""
        classes_preview = ", ".join(self.classes[:3])
        if len(self.classes) > 3:
            classes_preview += ", ..."

        type_ = "".join(
            [
                "A" if self.is_auxiliary else "",
                "O" if self.is_object else "",
                "S" if self.is_sequence else "",
            ]
        )

        return {
            "Model": self.name,
            "Type": str(type_),
            "Class Preview": classes_preview,
            "Class No.": len(self.classes),
            "GPU Index": self.gpu_index,
            "Data Src": "extracted" if self.use_extracted_data else "model",
            "Mapping Src": self.class_resource,
            "Load Time": round(self.load_time, 4),
            "Loaded": self.is_loaded,
            "Error": " | ".join(self.error_message),
        }

    def load(self, force_live: bool = True):
        """Load model or extracted data."""
        start_time = time.time()
        if force_live:
            self._load_model()
        else:
            self._load_df()

        self.is_loaded = True
        self.load_time = time.time() - start_time

    def _load_df(self):
        """Load detections from extracted CSV file."""
        if not self.is_extraction_file_valid:
            self.logger.warning("Invalid extraction file, falling back to model")
            self._load_model()
            return
        try:
            df = pd.read_csv(self.extraction_file_path)
            self.indexed_df = df.groupby("filename")
            if df.empty:
                raise ValueError("Empty DataFrame")
            self.df = df
            self.indexed_df = df.groupby("filename")
            self.classes = df["name"].str.upper().unique().tolist()
            self.class_resource = "filename"
            self.use_extracted_data = True
        except Exception as e:
            self.logger.warning(f"Failed to load extracted data: {e}")
            self._load_model()

    def _load_model(self):
        """Load YOLO model weights."""
        try:
            # Determine device
            device = self._get_device()

            # Load weights
            if self.pt_file is None:
                raise FileNotFoundError(f"Model weights not found at {self.model_path}")

            self.model = YOLO(self.pt_file).to(device)
            self._set_class_name_mapping()

        except Exception as e:
            self.logger.exception(f"Failed to load model {self.name}")
            raise RuntimeError(f"Model loading failed: {e}") from e

    def _get_device(self) -> torch.device:
        """Get appropriate device for model."""
        if (
            torch.cuda.is_available()
            and 0 <= self.gpu_index < torch.cuda.device_count()
        ):
            return torch.device(f"cuda:{self.gpu_index}")

        self.error_message.append(
            f"Falling back to CPU (gpu_index={self.gpu_index}, "
            f"available={torch.cuda.device_count()})"
        )
        return torch.device("cpu")

    def save_extraction(self):
        """Save cumulative detections to CSV."""
        save_path = self.extraction_file_path.parent
        save_path.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame([det.to_dict() for det in self.cumulative_dets])
        if df.empty:
            raise ValueError(f"No detections found for [{self.name}]")
        else:
            df.to_csv(self.extraction_file_path, index=False)

    @staticmethod
    @lru_cache(maxsize=128)
    def normalize_model_name_mapping(s) -> str:
        match = re.match(r"^\{\d+: '([^']+)'}$", s)
        return match.group(1) if match else s

    def _set_class_name_mapping(self):
        """Set class names mapping from data.yaml or model metadata."""
        data_yaml_file = self.model_path / "data.yaml"

        if data_yaml_file.exists():
            self._load_classes_from_yaml(data_yaml_file)
        else:
            self._load_classes_from_model()

    def _load_classes_from_yaml(self, yaml_file: Path):
        """Load class mapping from data.yaml."""
        with open(yaml_file, "r") as f:
            data = yaml.safe_load(f)
            self.class_mapping = {
                k: v.upper() for d in data["names"] for k, v in d.items()
            }
            self.classes = list(self.class_mapping.values())
            self.class_resource = "data.yaml"

    def _load_classes_from_model(self):
        """Load class mapping from model metadata."""
        dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)
        raw_classes = list(self.model(dummy_img, verbose=False)[0].names.values())

        self.classes = [
            self.normalize_model_name_mapping(cls).upper() for cls in raw_classes
        ]
        self.class_mapping = dict(enumerate(self.classes))
        self.class_resource = "metadata"

    def gpu_warmup_check(self, image_path: Path):
        warmup_msg = ""
        if image_path.exists():
            try:
                gpu_initiateimage = cv2.imread(str(image_path))
                if gpu_initiateimage is not None:
                    cv2.cvtColor(gpu_initiateimage, cv2.COLOR_BGR2RGB)
                else:
                    warmup_msg = (
                        f"Could not read GPU initiation image from {image_path}"
                    )
            except Exception as e:
                warmup_msg = f"Error processing GPU initiation image: {e}"
        else:
            warmup_msg = f"GPU initiation image not found at {image_path}"

        if warmup_msg:
            self.error_message.append(warmup_msg)

    def add_cumulative_dets(self):
        """Add current detections to cumulative list."""
        self.cumulative_dets.extend(self.dets)

    def _create_detection(self, obj: dict):
        """Create detection object from dict."""
        bb = BoundingBox(obj["xmin"], obj["ymin"], obj["xmax"], obj["ymax"])
        args = {
            k: v for k, v in obj.items() if k in ["filename", "score", "name", "cls_id"]
        }

        if "name" in args and isinstance(args["name"], str):
            args["name"] = args["name"].upper()

        if self.is_sequence:
            return SequenceDetection(**args, bb=bb, window=int(obj.get("window", 0)))

        return ObjectDetection(**args, bb=bb) if bb.is_in_valid_region() else None

    def process_extracted_df(
        self,
        frame_index: int,
        confidence_score: float | None = None,
    ):
        df = self.df[self.df["filename"] == frame_index].copy()

        if confidence_score:
            if isinstance(confidence_score, dict):
                df = df[df["score"] >= df["name"].map(confidence_score).fillna(0)]
            else:
                df = df[df["score"] >= confidence_score]

        detections = []
        for obj in df.to_dict(orient="records"):
            det = self._create_detection(obj)
            if det:
                detections.append(det)
        self.dets = detections

    def process_sequence_model(
        self,
        grids: list[Image.Image],
        frame_index: int,
        batchtag: list[int],
    ):
        """
        Generating object detections for objects using the given YOLO model.
        Args:
            grids (list[Image.Image]): The input frame as an Image object.
            frame_index (int): The current frame number.
            batchtag (list[int]): The current batchtag list.
        """
        if len(grids) == 0:
            self.dets = []
            return

        try:
            detections = self.get_detection_results(
                frame=grids,
                frame_index=frame_index,
                batchtag=batchtag,
            )
            self.dets = [
                SequenceDetection.from_detect_result(det) for det in detections
            ]
        except Exception as e:
            self.dets = []
            self.logger.warning(
                f"[{self.name}] failed to get detections for objects: {e}"
            )

    def process_object_model(
        self,
        frame: np.ndarray,
        frame_index: int,
    ):
        """
        Generating object detections for objects using the given YOLO model.
        Args:
            frame (np.ndarray): The input frame as an Image object.
            frame_index (int): The current frame number.
        """
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        try:
            detections = self.get_detection_results(
                frame=frame,
                frame_index=frame_index,
            )
            self.dets = [
                ObjectDetection.from_detect_result(det)
                for det in detections
                if det.bb.is_in_valid_region()
            ]
        except Exception as e:
            self.dets = []
            self.logger.warning(
                f"[{self.name}] failed to get detections for objects: {e}"
            )
            raise ValueError(f"[{self.name}] failed at frame {frame_index}: {e}")

    def get_detection_results(
        self,
        frame: np.ndarray | Image.Image | list[Image.Image],
        frame_index: int,
        verbose: bool = False,
        batchtag: list[int] | None = None,
    ) -> list[DetectionResult]:
        """Run YOLO inference and return structured detection results.
        Args:
            frame (np.ndarray): The input frame as an Image object.
            frame_index (int): The current frame number.
            verbose (bool): Output.
            batchtag (list[int]): A list of batch tags.

        Raises:
            Exception: Any errors from YOLO inference or result parsing.
        """
        results = self.model(frame, verbose=verbose)

        detections: list[DetectionResult] = []
        for bid, result in enumerate(results):
            if hasattr(result, "boxes") and result.boxes:
                detections.extend(
                    self._parse_box_detections(result, frame_index, batchtag, bid)
                )
            elif hasattr(result, "probs") and result.probs:
                detections.extend(
                    self._parse_prob_detections(result, frame_index, batchtag, bid)
                )

        return detections

    def _parse_box_detections(self, result, frame_index: int, batchtag, bid: int):
        """Parse box-based detections."""
        detections = []
        for box in result.boxes:
            class_id = int(box.cls.item())
            class_name = self.class_mapping.get(class_id, "")
            score = round(box.conf.item(), 3)
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            detections.append(
                DetectionResult(
                    filename=str(frame_index),
                    cls_id=class_id,
                    name=class_name,
                    score=score,
                    bb=BoundingBox(x1, y1, x2, y2),
                    batchtag=batchtag[bid] if batchtag else None,
                )
            )
        return detections

    def _parse_prob_detections(self, result, frame_index: int, batchtag, bid: int):
        """Parse probability-based detections (classification)."""
        detections = []
        for class_id, conf in zip(result.probs.top5, result.probs.top5conf):
            score = round(conf.item(), 2)
            if score > 0.1:
                class_name = self.class_mapping.get(class_id, "")
                detections.append(
                    DetectionResult(
                        filename=str(frame_index),
                        cls_id=class_id,
                        name=class_name,
                        score=score,
                        bb=BoundingBox(0, 0, 0, 0),
                        batchtag=batchtag[bid] if batchtag else None,
                    )
                )
        return detections

    def get_seq_grids(
        self,
        frame: np.ndarray,
        draw_objs: list[ObjectDetection],
        frame_index: int = 0,
        frame_interval: int = 5,
    ):
        """Generating sequences of objects using the given YOLO model.

        Args:
            frame (np.ndarray): The input frame as an Image object.
            draw_objs (list[ObjectDetection]): A list of objects to be drawn.
            frame_index (int): The current frame number.:
            frame_interval (int): The current frame interval.
        Returns:
            grids (list[Image.Image]): The output frame as an Image object.
        """
        # Only process on interval frames
        processed_frame = frame

        if frame_index % frame_interval == 0:
            if self.seq_config.use_draw_objs:
                # Only copy if we need to draw
                processed_frame = frame.copy()
                processed_frame = draw_boxes_for_seq(processed_frame, draw_objs)

            # Crop black bars (consider caching crop parameters if static)
            processed_frame = crop_black_bars(
                processed_frame, cut_percent=self.seq_config.crop_sq
            )

            self.seq_buffer.append(processed_frame)

        # Early return if buffer not ready
        if len(self.seq_buffer) < self.seq_config.buffer_size:
            return []

        if len(self.seq_buffer) > self.seq_config.buffer_size:
            self.seq_buffer.pop(0)

        grid_collector = []
        grid_size = self.seq_config.grid_size
        target_size = self.seq_config.target_size
        custom_gaps = self.seq_config.custom_gaps
        seq_buffer = self.seq_buffer

        for gaps_set in custom_gaps:
            # Sample frames from the buffer based on the gap indices
            sampled_frames = [
                seq_buffer[g]
                if len(seq_buffer) > abs(g)
                else np.zeros_like(processed_frame)
                for g in gaps_set
            ]

            # Combine sampled frames into a grid
            rows_of_images = [
                np.concatenate(sampled_frames[i : i + grid_size], axis=1)
                for i in range(0, self.seq_config.total_images, grid_size)
            ]
            grid_img_np = np.concatenate(rows_of_images, axis=0)

            # Convert to PIL Image, resize, and store
            pil_img = Image.fromarray(cv2.cvtColor(grid_img_np, cv2.COLOR_BGR2RGB))
            pil_img = pil_img.resize((target_size, target_size))
            grid_collector.append(pil_img)
        return grid_collector


T = TypeVar("T")


class ModelManager:
    def __init__(
        self,
        type: str,
        raceid: int,
        run_mode: RunMode,
        model_names: list[str],
        extraction_path: Path,
        pt_name: str = "best",
        gpu_index: int = -999,
        base_model_memory: int = 500,
        fps: float = 25,
        frame_interval: int = 5,
        use_cpu: bool = False,
        load_model: bool = False,
        save_grid: bool = False,
        model_root_path: Path | None = Path(__file__).parent,
    ):
        self.type = type
        self.raceid = raceid
        self.model_names = model_names
        self.extraction_path = extraction_path
        self.pt_name = pt_name
        self.gpu_idx = gpu_index
        self.base_model_memory = base_model_memory
        self.use_cpu = use_cpu
        self.run_mode = run_mode
        self.save_grid = save_grid
        self.model_root_path = model_root_path
        self.is_gpu_available = torch.cuda.is_available()
        self.logger = logging.getLogger(self.__class__.__name__)

        grid_save_path = os.getenv("GRID_SAVE_PATH", None)
        remote_model_root_path = os.getenv("PRODUCTION_MODEL_PATH", None)
        self.grid_save_path = Path(grid_save_path) if grid_save_path else None
        self.remote_model_root_path = (
            Path(remote_model_root_path) if remote_model_root_path else None
        )

        self.gpu_image_path = self.model_root_path / "gpuInitiateimage.jpg"
        self.model_type_path = self.model_root_path / type
        self.model_memory_dict = load_config_yaml(
            self.model_root_path, filename="model_memory"
        )

        self.load_time: float = 0

        self.gpu_assignments = self.assign_best_gpu()
        self.main_model: YOLOModel | None = None
        self.models: dict[str, YOLOModel] = {}

        for model_name in self.model_names:
            extraction_path = (
                self.extraction_path / model_name / f"{self.raceid}.csv"
                if self.extraction_path
                else None
            )
            base_memory = self.model_memory_dict.get(model_name, base_model_memory)
            model = YOLOModel(
                name=model_name,
                model_path=self.model_type_path / model_name,
                gpu_index=self.gpu_assignments.get(model_name, -999),
                extraction_file_path=extraction_path,
                base_memory=base_memory,
                fps=fps,
                frame_interval=frame_interval,
            )

            self.models[model_name] = model

        self.obj_models = [model for model in self.models.values() if model.is_object]
        self.seq_models = [model for model in self.models.values() if model.is_sequence]

        main_models = [m for m in self.models.values() if m.is_main]
        self.main_model = main_models[0] if main_models else None
        if not self.main_model:
            raise RuntimeError(f"Main model not found")

        if len(main_models) > 1:
            self.logger.warning(f"{self.main_model.name} has multiple main models")

        if run_mode == RunMode.DYNAMIC_LIVE:
            is_main_not_extracted = [
                m.name for m in main_models if not m.is_extraction_file_valid
            ]
            if is_main_not_extracted:
                self.logger.warning(
                    "%s not extracted for %s, forcing live mode",
                    " | ".join(is_main_not_extracted),
                    self.raceid,
                )
                self.run_mode = RunMode.FORCE_LIVE

        if RunMode.FORCE_LIVE:
            if not self._check_gpu_availability():
                self.logger.warning(
                    "GPU validation failed. ModelManager initialization aborted."
                )
                return

            self.check_models_existence()

        if load_model:
            self.load_models()

    @cached_property
    def min_required_frame(self) -> int:
        return max([seq.seq_config.buffer_size for seq in self.seq_models], default=0)

    @staticmethod
    def filter_track_model(track: str | int, model_names: list[str]) -> str | None:
        track_suffix = (
            f"T{track}" if isinstance(track, str) else f"T{str(track).zfill(3)}"
        )
        general = None
        for name in model_names:
            if "ALL" in name:
                general = name
            if track_suffix in name:
                return name
        return general

    @property
    def is_all_extracted(self) -> bool:
        return all(model.is_extraction_file_valid for model in self.models.values())

    @property
    def is_all_model_exist(self) -> bool:
        return all(info.pt_file is not None for info in self.models.values())

    @property
    def is_all_loaded(self) -> bool:
        return all(info.is_loaded for info in self.models.values())

    @property
    def all_detected(self) -> bool:
        return all(model.dets is not None for model in self.models.values())

    def total_memory(self, dynamic: bool = False) -> float:
        total = []
        for model in self.models.values():
            if dynamic and model.is_extraction_file_valid:
                continue
            else:
                total.append(model.base_memory)
        return sum(total) + 500  # for frame detection

    def _check_gpu_availability(self, use_cpu: bool = False) -> bool:
        if not torch.cuda.is_available():
            if use_cpu:
                self.logger.warning(
                    "No CUDA GPU available. Falling back to CPU for all models."
                )
                self.gpu_assignments = {name: -1 for name in self.model_names}
            else:
                return False

        num_gpus = torch.cuda.device_count()

        if self.gpu_idx == -999:
            # Auto-assign the best GPU for each model
            for model_name in self.model_names:
                assigned_gpu = self.gpu_assignments[model_name]
                if assigned_gpu < 0:
                    if use_cpu:
                        self.logger.warning(
                            f"Failed to assign GPU for model {model_name}, using CPU."
                        )
                        self.gpu_assignments[model_name] = -1
                    else:
                        return False
                        # raise RuntimeError(f"Failed to assign GPU for model {model_name}")
                else:
                    self.gpu_assignments[model_name] = assigned_gpu
        elif 0 <= self.gpu_idx < num_gpus:
            self.gpu_assignments = {name: self.gpu_idx for name in self.model_names}
        else:
            if use_cpu:
                self.logger.warning(
                    f"Invalid GPU index {self.gpu_idx}. Falling back to CPU."
                )
                self.gpu_assignments = {name: -1 for name in self.model_names}
            else:
                return False
                # raise RuntimeError(f"Invalid GPU index {self.gpu_idx}")

        return True

    def assign_best_gpu(self) -> dict[str, int]:
        """
        Assign GPUs to models based on available memory.
        Returns empty dict if no GPUs are available.
        """
        if not torch.cuda.is_available():
            self.logger.warning("No GPUs available for assignment.")
            return {}

        gpus = {}
        try:
            result = os.popen(
                "nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader,nounits"
            ).read()

            for i, line in enumerate(result.strip().splitlines()):
                parts = line.split(", ")
                if len(parts) >= 3:
                    used, total = map(int, parts[1:3])
                    gpus[i] = [used, total]
        except Exception as e:
            self.logger.error(f"Error getting GPU information: {e}")
            return {}

        if not gpus:
            self.logger.warning("No GPU information available for assignment.")
            return {}

        sorted_gpus = dict(
            sorted(gpus.items(), key=lambda x: x[1][1] - x[1][0], reverse=True)
        )

        assignments = {}
        for name in self.model_names:
            if self.gpu_idx != -999 and self.gpu_idx in sorted_gpus:
                used, total = sorted_gpus[self.gpu_idx]
                if used + self.base_model_memory < total:
                    assignments[name] = self.gpu_idx
                    sorted_gpus[self.gpu_idx][0] += self.base_model_memory
                    continue

            for idx, (used, total) in sorted_gpus.items():
                if used + self.base_model_memory < total:
                    assignments[name] = idx
                    sorted_gpus[idx][0] += self.base_model_memory
                    break
            else:
                assignments[name] = -1  # fallback to CPU

            sorted_gpus = dict(
                sorted(
                    sorted_gpus.items(), key=lambda x: x[1][1] - x[1][0], reverse=True
                )
            )

        return assignments

    def load_models(self):
        for model in self.models.values():
            model.load(force_live=self.run_mode == RunMode.FORCE_LIVE)
        summary = [info.to_dict() for info in self.models.values()]
        self.load_time = sum(info.load_time for info in self.models.values())
        self.logger.info(
            f"[ModelManager] mode: {str(self.run_mode)} \n{list_dict_table(summary)}"
        )

    def check_models_existence(self):
        if self.is_all_model_exist:
            self.logger.info(f"All models folder exists")
        else:
            self.copy_model()
            if not self.is_all_model_exist:
                missing = [
                    str(info.model_path)
                    for info in self.models.values()
                    if not info.is_folder_exist
                ]
                raise FileNotFoundError(f"Missing model folders: {missing}")

    def copy_model(self):
        self.check_remote_model_path()
        remote_model_type_path = self.remote_model_root_path / self.type
        for model_name, model_info in self.models.items():
            if not model_info.model_path.exists():
                model_info.model_path.parent.mkdir(parents=True, exist_ok=True)

                self.logger.warning(
                    f"{model_name} not found at {model_info.model_path}, copy from {self.remote_model_root_path}"
                )
                src = remote_model_type_path / model_name
                dst = self.model_type_path / model_name
                if src.exists() and not dst.exists():
                    shutil.copytree(src, dst, dirs_exist_ok=True)

        if not self.gpu_image_path.exists():
            self.logger.warning(
                f"No GPU image found at {self.gpu_image_path}, copy from {self.remote_model_root_path}"
            )
            shutil.copy(
                self.remote_model_root_path / "gpuInitiateimage.jpg",
                self.model_root_path,
            )

    def check_remote_model_path(self):
        if self.remote_model_root_path is None:
            raise FileNotFoundError(
                f"PRODUCTION_MODEL_PATH not set, remote model path unavailable."
            )
        else:
            try:
                self.remote_model_root_path.mkdir(parents=True, exist_ok=True)
            except Exception as e:
                raise FileNotFoundError(
                    f"PRODUCTION_MODEL_PATH not set, remote model path unavailable, {e}"
                )

    @staticmethod
    def collect_model_labels(
        model_root: str | Path | None = None,
        output_yaml: str | Path | None = None,
    ):
        root_path = Path(os.getenv("PYTHONPATH")) / "models"
        model_root = Path(model_root) if model_root else root_path
        output_yaml = output_yaml if output_yaml else model_root / "model_labels.yaml"
        all_labels = defaultdict(dict)

        for pt_file in model_root.rglob("*best.pt"):
            model_folder = pt_file.parent.parent.stem
            race_folder = pt_file.parent.parent.parent.stem
            try:
                model = YOLO(str(pt_file))
                labels = ModelManager.normalize_labels(model.names)
                all_labels[race_folder][model_folder] = labels
            except Exception as e:
                print(f"⚠️ Failed to load {pt_file}: {e}")

        with open(output_yaml, "w") as f:
            yaml.dump(dict(all_labels), f, allow_unicode=True)

        print(f"✅ Collected labels saved to {output_yaml}")

    @staticmethod
    def normalize_labels(raw: dict) -> dict[int, str]:
        """Normalize YOLO model labels (fix stringifies dicts)."""
        normalized = {}
        for k, v in raw.items():
            if isinstance(v, str):
                try:
                    parsed = ast.literal_eval(v)
                    if isinstance(parsed, dict) and len(parsed) == 1:
                        normalized[int(k)] = list(parsed.values())[0]
                    else:
                        normalized[int(k)] = str(parsed)
                except Exception:
                    normalized[int(k)] = v
            else:
                normalized[int(k)] = v
        return normalized

    def save_extractions(self):
        self.logger.info(f"[Model Manger] Saving extractions for {[self.raceid]} race")
        self.logger.info(f"[Model Manger] Extraction root path: {self.extraction_path}")
        for model in self.models.values():
            try:
                if model.use_extracted_data:
                    self.logger.info(
                        f"[Model Manger] [{model.name}] use extracted data, skipping"
                    )
                else:
                    model.save_extraction()
                    self.logger.info(f"✅ Extraction saved for [{model.name}]")
            except Exception as e:
                self.logger.exception(
                    f"❌ Failed to save extraction for [{model.name}]: {e}"
                )

    def process_obj_models(self, frame: np.ndarray, frame_index: int):
        for model in self.obj_models:
            if model.use_extracted_data:
                model.process_extracted_df(frame_index=frame_index)
            else:
                model.process_object_model(frame=frame, frame_index=frame_index)

    def process_seq_models(
        self,
        frame: np.ndarray,
        frame_index: int,
        frame_interval: int,
        draw_objs: list[ObjectDetection],
    ):
        for model in self.seq_models:
            need_grid = not model.use_extracted_data or self.save_grid
            grids = None
            if need_grid:
                grids = model.get_seq_grids(
                    frame=frame,
                    draw_objs=draw_objs,
                    frame_index=frame_index,
                    frame_interval=frame_interval,
                )
            if self.save_grid:
                self.save_grids(grids=grids, frame_index=frame_index, model=model)

            if model.use_extracted_data:
                model.process_extracted_df(frame_index=frame_index)
            else:
                model.process_sequence_model(
                    grids=grids, frame_index=frame_index, batchtag=[16]
                )

    def save_all_dets_record(self):
        for model in self.models.values():
            model.add_cumulative_dets()

    def get_model_labels(self, keywords: list[str]) -> list[str]:
        models = self.models.values()
        model = next(
            (m for m in models if any(keyword in m.name for keyword in keywords)),
            None,
        )
        return model.classes if model else []

    def get_obj_det(self, keywords: list[str]) -> list[ObjectDetection]:
        return self._get_detections(models=self.obj_models, keywords=keywords)

    def get_seq_det(self, keywords: list[str]) -> list[SequenceDetection]:
        return self._get_detections(models=self.seq_models, keywords=keywords)

    @staticmethod
    def _get_detections(models: list[YOLOModel], keywords: list[str]) -> list[T]:
        """
        Generic helper to get detections from a list of models
        whose name contains any of the provided keywords.
        """
        model = next(
            (m for m in models if any(keyword in m.name for keyword in keywords)),
            None,
        )
        return model.dets if model else []

    def save_grids(self, grids: list[Image.Image], frame_index: int, model: YOLOModel):
        grid_save_path = self.grid_save_path / model.name / str(self.raceid)
        grid_save_path.mkdir(parents=True, exist_ok=True)
        for grid_idx, grid in enumerate(grids, start=1):
            filename = f"{self.raceid}_{str(frame_index).zfill(6)}_{grid_idx}.jpg"
            image_path = grid_save_path / filename
            grid.save(image_path)

    @staticmethod
    def copy_models(
        race_type: str,
        model_names: list[str],
        local_path: Path | None = None,
        logger: logging.Logger = logging.getLogger(__name__),
    ):
        root_path = os.getenv("PYTHONPATH")
        remote_model_root_path = os.getenv("PRODUCTION_MODEL_PATH")

        if not root_path or not remote_model_root_path:
            raise RuntimeError("PYTHONPATH or PRODUCTION_MODEL_PATH not set")

        local_path = local_path or Path(root_path) / "models"
        remote_model_root_path = Path(remote_model_root_path)
        gpu_image_path = local_path / "gpuInitiateimage.jpg"

        remote_model_type_path = remote_model_root_path / race_type
        local_model_type_path = local_path / race_type

        local_model_type_path.mkdir(parents=True, exist_ok=True)

        for model_name in model_names:
            src = remote_model_type_path / model_name
            dst = local_model_type_path / model_name

            if not src.exists():
                logger.warning(f"[Model Manager] {src} does not exist, skipping.")
                continue

            # --- Copy full model folder if not exists ---
            if not dst.exists():
                shutil.copytree(src, dst, dirs_exist_ok=True)
                logger.info(f"[Model Manager] {model_name} copied to {dst}")
            else:
                logger.info(
                    f"[Model Manager] {model_name} already exists, verifying weights..."
                )

            # --- Check and copy missing weight file ---
            weight_dst = dst / "weights" / "best.pt"
            weight_src = src / "weights" / "best.pt"
            if not weight_dst.exists():
                if weight_src.exists():
                    weight_dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy(weight_src, weight_dst)
                    logger.info(
                        f"[Model Manager] Missing weight file copied: {weight_dst}"
                    )
                else:
                    logger.warning(
                        f"[Model Manager] No weight file found at {weight_src}"
                    )

        # --- Copy GPU image if missing ---
        if not gpu_image_path.exists():
            src_gpu = remote_model_root_path / "gpuInitiateimage.jpg"
            if src_gpu.exists():
                shutil.copy(src_gpu, gpu_image_path)
                logger.info(f"[Model Manager] GPU image copied to {gpu_image_path}")
            else:
                logger.warning(f"[Model Manager] No GPU image found at {src_gpu}")
