import cv2
import numpy as np
from collections import deque


class Foggy:
    """
    Fog detection using sharpness and brightness metrics from image crops.

    Attributes:
        length (int): Number of frames to keep in the rolling buffer.
        crop_w (int): Number of horizontal divisions.
        crop_h (int): Number of vertical divisions.
        sharpness_th (float): Sharpness threshold for fog detection.
        brightness_th (float): Brightness threshold for fog detection.
    """

    def __init__(
        self,
        length: int,
        crop_w: int = 3,
        crop_h: int = 1,
        sharpness_th: float = 0.988,
        brightness_th: float = 0.40,
    ):
        self.length = length
        self.crop_w = crop_w
        self.crop_h = crop_h
        self.sharpness_th = sharpness_th
        self.brightness_th = brightness_th

        self.sharpness_buffer = deque([], self.length)
        self.brightness_buffer = deque([], self.length)

    def get_length(self):
        return self.length

    def collect(self, sharpness: float, brightness: float):
        """Collect sharpness and brightness values from image crops."""
        self.sharpness_buffer.append(sharpness)
        self.brightness_buffer.append(brightness)

    def clear(self):
        """Clear the buffer by filling with zeros."""
        self.sharpness_buffer.clear()
        self.brightness_buffer.clear()
        self.sharpness_buffer.extend([0] * (self.length - 1))
        self.brightness_buffer.extend([0] * (self.length - 1))

    def run(self, gray: np.ndarray) -> tuple[int, float, float]:
        """Run fog detection on a frame.

        Args: gray (np.ndarray): The input frame in grayscale.

        Returns:
            tuple: (fog_level, sharpness_avg, value_avg)

            - fog_level: 0 (clear), 1 (slightly foggy), 2 (foggy)
            - sharpness_avg: Mean edge-based sharpness metric
            - value_avg: Mean brightness-based value metric
        """
        blurred = cv2.blur(gray, (5, 5))
        height, width = blurred.shape

        for ih in range(self.crop_h):
            for iw in range(self.crop_w):
                x = int(width * iw / self.crop_w)
                y = int(height * ih / self.crop_h)
                w = int(width / self.crop_w)
                h = int(height / self.crop_h)
                crop = blurred[y : y + h, x : x + w]

                edges = cv2.Canny(crop, 20, 20)
                sharpness = 1 - np.sum(edges) / (edges.size * 255)
                brightness = 1 - cv2.mean(crop)[0] / 255

                self.collect(sharpness, brightness)

        sharpness_avg = float(np.mean(self.sharpness_buffer))
        brightness_avg = float(np.mean(self.brightness_buffer))

        if (sharpness_avg > 0.99 and brightness_avg < 0.4) or (
            sharpness_avg > 0.985 and brightness_avg < 0.3
        ):
            return 2, sharpness_avg, brightness_avg  # Foggy
        elif sharpness_avg > 0.98 and brightness_avg < 0.6:
            return 1, sharpness_avg, brightness_avg  # Slightly foggy
        else:
            return 0, sharpness_avg, brightness_avg  # Clear
