import re
import cv2
import torch
import easyocr
import logging
import numpy as np
from unidecode import unidecode
from rapidfuzz import process, fuzz

from ..structures import BoundingBox


class MatchText:
    def __init__(
        self,
        track_map: dict[int, list[str]],
        threshold: float = 0.65,
        margin: tuple[float, float] = (0.05, 0.2),
        use_gpu: bool = True,
        logger: logging.Logger | None = None,
    ):
        """
        :param track_map: Dictionary mapping track IDs to lists of track name candidates.
        :param threshold: Fuzzy matching threshold (0.0–1.0).
        :param use_gpu: Whether to use GPU for OCR if available.
        """
        if not (0.0 <= threshold <= 1.0):
            raise ValueError("Threshold must be between 0.0 and 1.0")

        # Store last OCR results
        self.bb: BoundingBox | None = None
        self.text: str = ""
        self.confidence: float = 0.0

        self.margin = margin
        self.use_gpu = use_gpu
        self.threshold = threshold * 100  # RapidFuzz expects 0–100
        self.logger = logger or logging.getLogger(__name__)

        # Flatten the name → id map
        self.original_map: dict[str, int] = {}
        for track_id, names in track_map.items():
            for name in names:
                self.original_map[name] = track_id

        # Normalized name → original name
        self.normalized_map = self._normalize()

        # Initialize EasyOCR
        self._init_easyocr()

    def _init_easyocr(self):
        """Initialize EasyOCR reader with GPU support if available."""
        try:
            gpu_available = torch.cuda.is_available() and self.use_gpu

            self.reader = easyocr.Reader(
                ["fr", "en"],  # French and English
                gpu=gpu_available,
                verbose=False,
            )

            device = "GPU" if gpu_available else "CPU"
            self.logger.info(f"EasyOCR initialized with {device}")

        except Exception as e:
            self.logger.error(f"Failed to initialize EasyOCR: {e}")
            raise

    def _normalize(self) -> dict[str, str]:
        normalized_map: dict[str, str] = {}

        for text in self.original_map:
            base = unidecode(text.upper())  # Normalize case and accents
            variants = set()

            # Generate basic variants
            variants.add(base)
            variants.add(base.replace("-", ""))
            variants.add(base.replace(" ", ""))
            variants.add(base.replace("-", " "))
            variants.add(base.replace(" ", "-"))
            variants.add(
                re.sub(r"[-\s_]", "", base)
            )  # Aggressively remove all separators

            for variant in variants:
                normalized_map[variant] = text  # Map normalized → original

        return normalized_map

    def ocr(self, image: np.ndarray) -> str:
        """
        Run OCR on an image and return normalized line of characters/words.
        """
        try:
            # Convert to RGB if needed
            if len(image.shape) == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            elif image.shape[2] == 4:  # RGBA
                image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
            elif image.shape[2] == 3:  # BGR
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # Run detection and recognition
            results = self.reader.readtext(
                image, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZÀÂÄÉÈÊËÎÏÔÖÙÛÜÇ -", detail=1
            )

            if results:
                # take the best match (highest confidence)
                best = max(results, key=lambda r: r[2])
                bb_points, text, conf = best

                h, w = image.shape[:2]

                # compute bounding box
                x_min = int(min(p[0] for p in bb_points))
                y_min = int(min(p[1] for p in bb_points))
                x_max = int(max(p[0] for p in bb_points))
                y_max = int(max(p[1] for p in bb_points))

                # add margin (e.g. 10% of height/width)
                margin_x = int((x_max - x_min) * self.margin[0])
                margin_y = int((y_max - y_min) * self.margin[1])

                x_min = max(0, x_min - margin_x)
                y_min = max(0, y_min - margin_y)
                x_max = min(w, x_max + margin_x)
                y_max = min(h, y_max + margin_y)

                self.bb = BoundingBox(x_min, y_min, x_max, y_max)

                self.text = text
                self.confidence = conf

                return text.strip()

            return ""

        except Exception as e:
            self.logger.warning(f"[OCR ERROR] Failed to extract text: {e}")
            return ""

    def match(self, image: np.ndarray) -> tuple[str, int, int]:
        """
        OCR + fuzzy match from image input.
        :param image: Region of image containing text (grayscale or color).
        :return: (matched name, track_id, score) or ("", -1, -1)
        """
        try:
            text = self.ocr(image)
            if not text:
                return "", -1, -1

            # Normalize extracted text
            normalized_text = unidecode(text.upper()).replace(" ", "")

            # Always find best candidate, even below threshold
            matches = process.extract(
                normalized_text,
                self.normalized_map.keys(),
                scorer=fuzz.WRatio,  # better tolerance to OCR typos
                limit=3,  # top 3 suggestions
            )

            if not matches:
                return text, -1, -1

            # Pick the highest score
            best_norm_name, best_score, _ = matches[0]
            original_name = self.normalized_map[best_norm_name]
            track_id = self.original_map[original_name]

            # Log top candidates for debugging (optional)
            self.logger.debug(f"[OCR='{text}'] Best matches: {matches[:3]}")
            # Apply soft threshold: accept even if slightly below
            if best_score >= self.threshold:
                return original_name, track_id, best_score

            # Fallback: still return the top candidate (flag as uncertain)
            return original_name + "?", -1, best_score

        except Exception as e:
            self.logger.warning(f"[MATCH ERROR] Failed to match text: {e}")
            return "", -1, -1
