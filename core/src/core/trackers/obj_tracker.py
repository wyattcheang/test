from __future__ import annotations

import logging

import numpy as np

from typing import Callable, Iterable, Any
from sklearn.cluster import DBSCAN
from itertools import combinations
from collections import deque, defaultdict, Counter

from core.structures.stats import BBoxStats, TurningStats
from core.structures.detections import ObjectDetection, Direction, BoundingBox

from core.types.conf import RaceConf
from core.types.protocols import StreamTextProtocol


class Vote:
    """A deque-based voting system to keep track of the last n votes.

    Attributes
    ----------
    length : int
        The length of the deque.

    """

    def __init__(self, length: int, jockey_max: int = 0, sparseness_max: int = 6):
        self.length = length
        self.jockey_deque = deque([], self.length)
        self.sparseness_deque = deque([], self.length)
        self.jockey_max = jockey_max
        self.sparseness_max = sparseness_max

    def collect(self, jockey, sparseness):
        """Collects the votes and appends them to the deque.
        Args:
            jockey (float): The jockey element to be appended.
            sparseness (float): The sparseness element to be appended.
        Returns:
            tuple: The mean of the jockey and sparseness elements.
        """
        self.jockey_deque.append(jockey)
        self.sparseness_deque.append(sparseness)
        return np.mean(self.jockey_deque), np.mean(self.sparseness_deque)

    def clear(self):
        """
        Fill the deque with the default max values.
        """
        self.jockey_deque = deque([self.jockey_max] * self.length, maxlen=self.length)
        self.sparseness_deque = deque(
            [self.sparseness_max] * self.length, maxlen=self.length
        )


class BaseOBJTracker(StreamTextProtocol):
    def __init__(self, race_conf: RaceConf):
        self.race_conf = race_conf
        self.fps = race_conf.fps
        self.frame_interval = race_conf.frame_interval
        self.logger = logging.getLogger(self.__class__.__name__)
        self.directions: list[Direction] = list(Direction)

        self.frame_index = 0

        self.objects: list[ObjectDetection] = []
        self.raw_objects: list[ObjectDetection] = []
        self.area_outliers: list[ObjectDetection] = []
        self.cluster_outliers: list[ObjectDetection] = []

        self.object_queue: deque[list[ObjectDetection]] = deque(maxlen=10)
        self.raw_object_queue: deque[list[ObjectDetection]] = deque(maxlen=10)
        self.major_directions: tuple[Direction | None, Direction | None] = (
            self.get_major_directions()
        )
        self.direction_counts_queue: deque[dict[Direction, int]] = deque(maxlen=25)
        self.is_codirectional_queue: deque[bool] = deque([False] * 100, maxlen=100)
        self.votes = {
            direction: Vote(length=8) for i, direction in enumerate(self.directions)
        }

        self.nh = 0
        self.nh_multiplier = 0.9
        self.jockey_size = defaultdict(float, {key: 0 for key in self.directions})
        self.resolution = defaultdict(float, {key: 0 for key in self.directions})
        self.sparseness = defaultdict(float, {key: 0 for key in self.directions})
        self.cluster_label: np.ndarray = np.array([], dtype=int)

        self.valid_size = defaultdict(float, {key: 0 for key in self.directions[:4]})
        self.q_score = defaultdict(float, {key: 0 for key in self.directions[:4]})
        self.qc_score = defaultdict(float, {key: 0 for key in self.directions[:4]})
        self.spr_thresh = defaultdict(float, {key: 0 for key in self.directions[:4]})
        self.soft_thresh: list = [0.2, 0.2, 0.3]

        self.clear_votes()
        self.bbox_stats: BBoxStats = BBoxStats()
        self.turning_stats: TurningStats = TurningStats(
            nh=self.nh, fps=self.fps, frame_interval=self.frame_interval
        )

    @property
    def top_direction(self) -> Direction | None:
        """Returns the most common direction label or empty string."""
        counts = self.direction_counts
        return max(counts, key=counts.get) if counts else None

    @property
    def max_area(self) -> int:
        """Finds the maximum jockey size based on resolution.

        Returns:
            int: The largest value in jockey size corresponding to the highest resolution index.
        """
        return int(self.bbox_stats.max_area())

    @property
    def min_area(self) -> int:
        """Finds the minimum jockey size based on resolution.

        Returns:
            int: The largest value in jockey size corresponding to the highest resolution index.
        """
        return int(self.bbox_stats.min_area())

    @property
    def is_zoom_frame(self) -> bool:
        """Checks if the current frame is a zoom frame.

        Returns:
            bool: True if the maximum jockey size is greater than 10000 and there are at least 2 post_objects, False otherwise.
        """
        return self.max_area > 10000 and len(self.objects) >= 2

    @property
    def is_valid_objects(self) -> bool:
        return len(self.objects) > 0

    @property
    def is_invalid_detection(self) -> bool:
        """Checks if the number of detected objects is less than nh or if max_jockey_size is greater than 10000.
        Returns:
            bool: True if either condition is met, False otherwise.

        """
        zoom_with_less_nh = (
            self.is_zoom_frame
            and self._direction_streak_frame < 10
            and not self.has_sufficient_objects()
        )
        invalid_jockey_size = self.max_area < 500 or self.max_area > 35000
        return zoom_with_less_nh or invalid_jockey_size or not self.is_codirectional

    @property
    def valid_directions(self) -> set[Direction]:
        """Returns uppercase labels from post_objects."""
        directions = set(self.direction_counts.keys())
        if len(directions) == 3 and Direction.are_adjacent(directions):
            return directions

        return Direction.infer_toward(dcount=self.direction_counts)

    @property
    def raw_direction_counts(self) -> dict[Direction, int]:
        """Counts occurrences of each direction label based on 'self.raw_objects'."""
        return Counter(self.all_directions(is_raw=True))

    @property
    def direction_counts(self) -> dict[Direction, int]:
        """Counts occurrences of each direction label based on 'self.objects'."""
        return Counter(self.all_directions(is_raw=False))

    @property
    def is_codirectional(self) -> bool:
        """
        Check if all detected directions are roughly aligned.

        Returns
        -------
        bool
            True if all directions lie within at most three adjacent
            valid directions (e.g., FL, FRONT, FR). False otherwise.
        """
        valid_directions = set(self.valid_directions)
        directions = set(self.direction_counts.keys())

        if not directions or not valid_directions:
            return False

        if len(directions) > 3:
            return False

        is_all_valid = all(d in valid_directions for d in directions)
        return is_all_valid

    @property
    def is_unidirectional(self):
        """
        Check if all detections share the same direction.

        Returns
        -------
        bool
            True if there is exactly one unique direction. False otherwise.
        """
        return len(self.direction_counts.keys()) == 1

    @property
    def max_distance(self) -> float:
        bbs = [obj.bb for obj in self.objects]
        return BoundingBox.get_max_lateral_distance(bbs=bbs)

    @property
    def _direction_streak_frame(self) -> int:
        q = reversed(list(self.is_codirectional_queue))
        count = 0
        for is_uniform in q:
            if is_uniform:
                count += 1
            else:
                break
        return count

    def set_area_stats(self):
        bboxes = [obj.bb for obj in self.raw_objects]
        self.bbox_stats.update(bboxes)

    def set_resolution_and_sparseness(self):
        pass

    def _process(self):
        self.raw_objects = [
            obj for obj in self.raw_objects if obj.direction is not None
        ]
        self.raw_object_queue.append(self.raw_objects)

        self.set_area_stats()
        self.set_resolution_and_sparseness()

        self.filter_overlap_outliers()
        self.filter_area_outliers()
        self.filter_cluster_outliers()

    def _post_process(self):
        self.major_directions = self.get_major_directions()
        self.direction_counts_queue.append(self.direction_counts)
        self.is_codirectional_queue.append(self.is_codirectional)
        self.set_turning_stats()

    def is_sparse(self, threshold: float = 2.5) -> bool:
        is_sparseness = (
            max(self.sparseness.values()) if self.sparseness else 0
        ) >= threshold
        return (self.max_distance >= 450.0 and self.max_area <= 2000) or is_sparseness

    def is_outlier_detected(self) -> bool:
        """Check if there are unacceptable outliers."""
        outliers = self.cluster_outliers

        # If all outliers align with top_direction, treat them as acceptable
        if all(
            o.direction == self.top_direction
            for o in outliers
            if o.direction is not None
        ):
            return False

        return bool(outliers)

    def is_toward_direction(
        self, direction: Direction, unidirectional: bool = False
    ) -> bool:
        """
        Check whether all recorded directions are within a specified directional range.

        Parameters
        ----------
        direction : Direction
            The reference direction to test against.
        unidirectional : bool, optional
            If True, only the exact `direction` is considered valid.
            If False (default), the valid set includes the given `direction`
            and its adjacent directions as returned by `direction.get_adjacent_directions()`.

        Returns
        -------
        bool
            True if every key in `self.direction_counts` lies within the allowed direction set,
            False otherwise.
        """
        direction_set = (
            {direction} if unidirectional else direction.get_adjacent_directions()
        )
        return all(d in direction_set for d in self.direction_counts.keys())

    def is_toward_turning_direction(
        self, directions: Direction | Iterable[Direction], check_all: bool = True
    ) -> bool:
        target_dirs = self.turning_stats.ref_directions  # ideally a set
        if isinstance(directions, Direction):
            return directions in target_dirs
        if isinstance(directions, (list, tuple)):
            iterator = (d in target_dirs for d in directions)
            return all(iterator) if check_all else any(iterator)
        return False

    @property
    def toward_turning_direction_rate(self) -> float:
        if not self.direction_counts:
            return 0.0
        toward_sum = sum(
            v
            for d, v in self.direction_counts.items()
            if self.is_toward_turning_direction(d)
        )
        return toward_sum / sum(self.direction_counts.values())

    @property
    def is_any_toward_turning_direction(self):
        return self.turning_stats.is_turning("any")

    def is_low_score_outlier(
        self, obj: ObjectDetection, threshold: float = 0.5
    ) -> bool:
        """Check if an object is a low-score outlier."""
        if self.valid_directions:
            return obj.direction not in self.valid_directions
        return obj.score < threshold

    def filter_overlap_outliers(self) -> None:
        """
        Keep all high-confidence boxes.
        Drop a box only if:
            - score < conf_thresh
            - IoU >= iou_thresh with ANY higher-scoring box.
        """
        # Sort detections by descending confidence
        detections = sorted(self.objects, key=lambda d: d.score, reverse=True)
        keep: list[ObjectDetection] = []

        for i, det in enumerate(detections):
            if det.score >= 0.55:
                keep.append(det)  # always keep high-confidence boxes
                continue
            # For low-confidence boxes, check overlap with any higher box
            overlaps = [
                BoundingBox.get_iou(det.bb, other.bb) >= 0.85
                for other in keep  # only compare with already kept (higher score)
            ]
            if not any(overlaps):
                keep.append(det)
        self.objects = keep

    def filter_area_outliers(self):
        """
        Filter objects using the IQR (Interquartile Range) method on bounding box area.

        Outliers are stored in `self.area_outliers`, while inliers remain in `self.objects`.
        """
        if not self.raw_objects:
            self.area_outliers.clear()
            return

        kept, dropped = [], []
        for obj in self.raw_objects:
            if self.bbox_stats.is_area_inlier(obj.bb.area):
                kept.append(obj)
            else:
                dropped.append(obj)
        self.objects = kept
        self.area_outliers = dropped

    def filter_cluster_outliers(self, eps_factor: float = 3):
        """
        Detect and remove outlier objects using DBSCAN clustering.

        Each object's bounding box width and height are used to compute a representative
        average object size. The DBSCAN epsilon value is set to `avg_size * eps_factor`.
        Objects that DBSCAN assigns to the noise cluster (`label == -1`) are considered
        outliers. These are stored in `self.outlier_objects` and removed from `self.objects`.

        Parameters
        ----------
        eps_factor : float, optional (default=3)
            Scaling factor for DBSCAN's epsilon parameter. Larger values make the
            clustering more tolerant, smaller values make it stricter.

        Returns
        -------
        None
            Updates `self.objects` and `self.outlier_objects` in place.
        """
        n = len(self.objects)
        if n < 2:
            self.cluster_outliers.clear()
            return

        avg_size = self.bbox_stats.avg_size()
        eps = avg_size * eps_factor

        labels = self._cluster_objects(self.objects, eps=eps, min_samples=2)
        kept, dropped = [], []
        for obj, label in zip(self.objects, labels):
            if label != -1 or not self.is_low_score_outlier(obj):
                kept.append(obj)
            else:
                dropped.append(obj)

        self.objects = kept
        self.cluster_outliers = dropped

    def get_direction_streak_seconds(self) -> float:
        return self._direction_streak_frame / self.frame_interval

    def all_directions(self, is_raw=False) -> list[Direction]:
        """Returns uppercase labels from post_objects."""
        objects = self.raw_objects if is_raw else self.objects
        return [obj.direction for obj in objects]

    def get_major_directions(
        self, is_raw=False, queue_length: int = 1
    ) -> tuple[Direction | None, Direction | None]:
        if queue_length == 1:
            direction_counts = (
                self.raw_direction_counts if is_raw else self.direction_counts
            )
        else:
            direction_counts = self.get_avg_direction_count(
                is_raw=is_raw, queue_length=queue_length
            )

        total = sum(direction_counts.values())
        if total == 0:
            return None, None

        top_dir = max(direction_counts, key=direction_counts.get)
        top_ratio = direction_counts[top_dir] / total

        if top_dir.is_diagonal():
            return top_dir.split_components()

        if top_ratio < 0.5:
            return None, None

        if top_dir.is_lateral():
            detected_depths = {
                d.to_depth() for d in direction_counts if not d.is_lateral()
            }
            if len(detected_depths) == 1:
                return top_dir, detected_depths.pop()
            return top_dir, None

        if top_dir.is_depth():
            detected_laterals = {
                d.to_lateral() for d in direction_counts if not d.is_depth()
            }
            if len(detected_laterals) == 1:
                return detected_laterals.pop(), top_dir
            return None, top_dir
        return None, None

    def generalized_direction_counts(
        self, queue_length: int = 1, is_raw: bool = False
    ) -> dict[Direction, int]:
        """Convert 8 dimensional direction counts to 4 dimensional direction counts.
        The diagonal direction counts will be converted to the top direction whether it's lateral or depth.

        Args:
            queue_length (int, optional): How many direction counts to convert. Default to 1.
            is_raw (bool, optional): Whether the direction counts are raw. Default to False.

        Returns:
            dict[str, int]: Converted 4 dimensional direction counts.
        """
        if (top_dir := self.top_direction) is None or top_dir.is_diagonal():
            return {}

        counts = (
            self.raw_direction_counts
            if queue_length <= 1
            else self.get_avg_direction_count(queue_length, is_raw=is_raw)
        )

        reducer = (
            (lambda d: d.to_lateral())
            if top_dir.is_lateral()
            else (lambda d: d.to_depth())
        )

        result = defaultdict(int)
        for direction, count in counts.items():
            reduced = reducer(direction)
            result[reduced] += count

        if result := dict(result):
            return result
        else:
            return {}

    def has_dominant_direction(self, nh_factor: float) -> bool:
        """Check whether the current frame has a dominant direction.

        Args:
            nh_factor (float): The number of dominant direction thresholds to check.

        Returns:
            bool: True if the current frame has a dominant direction, False otherwise.
        """
        return self.direction_counts[self.top_direction] >= int(self.nh * nh_factor)

    def get_avg_direction_count(
        self, queue_length: int = 10, is_raw: bool = False
    ) -> dict[Direction, float]:
        """
        Computes the average occurrence of each object name (direction) over recent frames.

        Args:
            queue_length (int): The number of frames to average over. Default to 10
            is_raw (bool): Whether to use raw data or not. Default to False.
        Returns:
            dict: The average occurrence of top 4 objects name (direction) over recent frame.
        """
        queue = self.raw_object_queue if is_raw else self.object_queue
        if not queue:
            return {}

        recent_frames = list(queue)[-queue_length:]
        total_counts = sum(
            (
                Counter(obj.direction for obj in frame if obj.direction is not None)
                for frame in recent_frames
            ),
            Counter(),
        )
        frame_count = len(recent_frames)

        avg_counts = {k: v / frame_count for k, v in total_counts.items()}
        return dict(sorted(avg_counts.items(), key=lambda x: x[1], reverse=True)[:4])

    def clear_votes(self):
        """Clears the votes for all directions."""
        for vote in self.votes.values():
            vote.clear()

    def has_sufficient_objects(
        self, threshold: float = 0.55, is_raw: bool = False
    ) -> bool:
        """Checks if the number of post_objects is above a certain threshold.

        Args:
            threshold (float, optional): The threshold ratio of nh. Defaults to 0.55.
            is_raw (bool, optional): Whether the object is raw. Defaults to False.
        Returns:
            bool: True if the number of post_objects is greater than or equal to (nh * threshold), False otherwise.
        """
        objects = self.raw_objects if is_raw else self.objects
        return len(objects) >= self.nh * threshold

    def reset_values(self):
        self.raw_objects: list[ObjectDetection] = []
        self.objects: list[ObjectDetection] = []
        self.cluster_label: np.ndarray = np.array([], dtype=int)

    def get_trigger_direction(self) -> Direction | None:
        """
        Determines the trigger type based on resolution and sparseness scores.

        Returns:
            str | None: The trigger type ('Left', 'Right', 'Back', 'Front') or None if no match.
        """
        res = self.resolution
        spr = self.sparseness
        q = self.q_score
        qc = self.qc_score
        js = self.jockey_size
        vs = self.valid_size
        st = self.spr_thresh

        if (
            res[Direction.LEFT] >= q[Direction.LEFT]
            and spr[Direction.LEFT] <= st[Direction.LEFT]
            and res[Direction.RIGHT] < 0.1
            and spr[Direction.RIGHT] + spr[Direction.BACK] <= 1
        ):
            return Direction.LEFT

        if (
            res[Direction.RIGHT] > q[Direction.RIGHT]
            and spr[Direction.RIGHT] <= st[Direction.RIGHT]
            and res[Direction.LEFT] + res[Direction.BACK] < qc[Direction.RIGHT]
        ):
            return Direction.RIGHT

        if (
            res[Direction.BACK] >= q[Direction.BACK]
            and res[Direction.FRONT] <= 0.5
            and res[Direction.RIGHT] < qc[Direction.BACK]
            and spr[Direction.BACK] <= st[Direction.BACK]
            and js[Direction.BACK] < vs[Direction.BACK]
        ):
            return Direction.BACK

        if js[Direction.FRONT] < vs[Direction.FRONT] and (
            res[Direction.FRONT] >= 0.9
            or (
                res[Direction.FRONT] >= q[Direction.FRONT]
                and res[Direction.RIGHT] + res[Direction.BACK] <= qc[Direction.FRONT]
            )
        ):
            return Direction.FRONT

        return None

    def normalized_top_direction(
        self, is_depth: bool = False, reverse: bool = False
    ) -> Direction | None:
        """
        Maps the current top direction to a normalized 4-directional label.

        Args:
            is_depth (bool): Whether to convert using depth-based mapping (e.g., Front/Back).
            reverse (bool): Whether to reverse the mapping direction.

        Returns:
            str: Normalized direction label (e.g., 'Left', 'Right', 'Front', 'Back'), or empty string if unavailable.
        """
        if (top_dir := self.top_direction) is None:
            return None

        if is_depth:
            top_dir = top_dir.to_depth()
        else:
            top_dir = top_dir.to_lateral()

        return top_dir.reverse() if reverse else top_dir

    def get_bbs(
        self,
        bbs_actual=True,
        check_directions: set[Direction] | None = None,
    ) -> tuple[dict, dict]:
        """
        Extract bounding boxes (BBs) from post_obj and organize them into nested dictionaries.

        Args:
            bbs_actual (bool, optional): If True, uses direct BB labels; otherwise, maps to predefine labels. Defaults to True.
            check_directions (set[str], optional): A set of labels to check. Defaults to {"Left", "Bl", "Fl"}.
        Returns:
            bbs ([key: cluster: idx: value]): Dictionaries containing bounding boxes.
            bbs_area ([key: cluster: idx: value]): Dictionaries containing areas.
        """
        check_directions = check_directions or Direction.get_valid_directions(
            lateral=Direction.LEFT
        )
        bbs = defaultdict(lambda: defaultdict(dict))
        bbs_area = defaultdict(lambda: defaultdict(dict))

        for idx, (obj, cluster) in enumerate(zip(self.objects, self.cluster_label)):
            if not (direction := obj.direction):
                continue

            if not direction.is_depth() and not bbs_actual:
                continue

            key = direction if bbs_actual else direction.to_depth()

            # label = obj.name.upper()
            # if label not in self.DEPTH_MAP and not bbs_actual:
            #     continue
            # key = label if bbs_actual else self.DEPTH_MAP[label]

            bb = obj.bb
            bbs[key][cluster][idx] = (
                bb.xmin if direction in check_directions else bb.xmax
            )
            bbs_area[key][cluster][idx] = bb.area

        return dict(bbs), dict(bbs_area)

    def _jockey_contextfilter(
        self,
        jockeys: list[ObjectDetection],
        size_lower_thresh: float = 0.5,
        size_upper_thresh: float = 1.5,
        fallback_on_sparseness: bool = False,
    ) -> tuple[float, float, float, float]:
        """Filters out jockeys based on size and calculates sparseness.

        Args:
            jockeys ([ObjectDetection]): Jockeys' bounding box data.

        Returns:
            tuple: Normalized count of jockeys, sparseness, and median size.
        """
        if not jockeys:
            return 0, 0, 0, 0

        sizes = np.array([j.bb.area for j in jockeys])
        median_size = np.median(sizes) if sizes.size else 0

        filtered = [
            jockey
            for jockey, size in zip(jockeys, sizes)
            if median_size * size_lower_thresh < size < median_size * size_upper_thresh
        ]
        self.objects.extend(filtered)
        self.object_queue.append(self.objects)

        if fallback_on_sparseness and len(filtered) < self.nh / 3:
            filtered = jockeys

        spr, selected_median_size = self._get_sparseness(filtered)
        res = 0.0
        nh = int(self.nh * self.nh_multiplier) if spr == 1 else self.nh
        if nh > 0:
            res = min(len(filtered), nh) / nh
        return (
            res,
            spr,
            median_size,
            selected_median_size,
        )

    def _get_sparseness(
        self, objs: list[ObjectDetection], eps_factor: float = 1.5
    ) -> tuple[int, float]:
        """Analyzes how sparse the jockeys are in the detected bounding boxes using clustering.

        Args:
            objs ([ObjectDetection]): List of bounding boxes.

        Returns:
            tuple[int, float]: Sparseness value and the sparsity value.
        """
        if len(objs) < 2:
            return 0, 0

        width = float(np.median([obj.bb.width for obj in objs]))
        height = float(np.median([obj.bb.height for obj in objs]))
        median_area = width * height
        cluster_dist = max(width, height)
        eps = cluster_dist * eps_factor
        labels = self._cluster_objects(objs, eps=eps, min_samples=1)
        self.cluster_label = np.concatenate((self.cluster_label, labels), axis=0)
        return len(set(labels)), median_area

    def _check_nh(self):
        """
        Handles model over-predicting by removing bounding boxes with high IoU.
        Retains at most self.nh objects by removing the least confident detections.

        **Updates**
        - `self.pre_objects`: List of objects after removing the least confident detections.
        Returns:
            None
        """
        ious = {
            (i, j): BoundingBox.get_iou(self.raw_objects[i].bb, self.raw_objects[j].bb)
            for i, j in combinations(range(len(self.raw_objects)), 2)
        }
        sorted_ious = sorted(ious.items(), key=lambda x: x[1], reverse=True)

        rm_objs = set()
        while len(self.raw_objects) - len(rm_objs) > self.nh and sorted_ious:
            (i, j), _ = sorted_ious.pop(0)
            obj1, obj2 = self.raw_objects[i], self.raw_objects[j]
            remove = obj2 if obj1.score > obj2.score else obj1
            if remove not in rm_objs:
                rm_objs.add(remove)

        # Remove selected objects from the list
        self.raw_objects = [obj for obj in self.raw_objects if obj not in rm_objs]

    def get_direction_most_object_bb(self, direction: Direction) -> BoundingBox | None:
        bbs = [obj.bb for obj in self.objects if direction == direction]
        match direction:
            case Direction.LEFT:
                return min(bbs, key=lambda bb: bb.xmin)
            case Direction.RIGHT:
                return max(bbs, key=lambda bb: bb.xmax)
            case Direction.FRONT:
                return min(bbs, key=lambda bb: bb.ymin)
            case Direction.BACK:
                return max(bbs, key=lambda bb: bb.ymax)
            case _:
                return None

    @staticmethod
    def signed_angular_difference(angle: float, ref: float) -> float:
        """Signed shortest angular difference angle-ref ∈ (-180, 180]."""
        diff = (angle - ref + 180) % 360 - 180
        return diff

    @property
    def weighted_angle(self) -> float | None:
        return Direction.weighted_direction_average_angle(self.direction_counts)

    def set_turning_stats(self):
        self.turning_stats.set(
            frame_index=self.frame_index,
            direction_counts=self.direction_counts,
        )

    @staticmethod
    def _cluster_objects(
        objs: list[ObjectDetection],
        eps: float,
        min_samples: int = 1,
        algorithm: str = "kd_tree",
    ) -> np.ndarray:
        """Run DBSCAN on object centers with configurable parameters."""
        if len(objs) < 1:
            return np.array([])

        centers = np.array([obj.bb.center for obj in objs])
        db = DBSCAN(eps=eps, min_samples=min_samples, algorithm=algorithm).fit(centers)
        return db.labels_

    @staticmethod
    def format_dict(
        d: dict,
        *,
        filter_func: Callable = lambda k, v: True,
        float_fmt: str = "{:.2f}",
        capitalize_keys: bool = True,
    ) -> str:
        items = (
            (
                str(k).upper() if capitalize_keys else k,
                float_fmt.format(v) if isinstance(v, float) else str(v),
            )
            for k, v in d.items()
            if filter_func(k, v)
        )
        return " | ".join(f"{k}: {v}" for k, v in items)

    @property
    def text(self) -> str:
        """Returns the current state of the object tracker."""
        return "hi"

    def left_text(self) -> list[tuple[str, Any]]:
        lines = [
            ("objects (org | clean)", f"{len(self.raw_objects)} - {len(self.objects)}"),
            ("is_zoom_frame", self.is_zoom_frame),
            ("is_codirectional", self.is_codirectional),
            ("is_unidirectional", self.is_unidirectional),
            ("is_invalid_detection", self.is_invalid_detection),
            ("is_sparse", self.is_sparse()),
            ("is_outlier_detected", self.is_outlier_detected()),
        ]
        # txt = "\n".join(f"{key:<25}: {value}" for key, value in lines)
        return lines

    def right_text(self) -> list[tuple[str, Any]]:
        cluster_outlier_direction_count = Counter(
            obj.direction for obj in self.cluster_outliers
        )
        area_outlier_tuple = [
            (obj.direction, obj.bb.area) for obj in self.area_outliers
        ]
        lines = [
            ("top_direction", str(self.top_direction)),
            ("weighted_avg_angle", self.weighted_angle),
            ("direction_counts", Direction.formatter(self.direction_counts)),
            ("raw_direction_counts", Direction.formatter(self.raw_direction_counts)),
            ("major_directions", tuple(map(str, self.major_directions))),
            ("valid_directions", Direction.formatter(self.valid_directions)),
            ("streak duration (s)", round(self.get_direction_streak_seconds(), 2)),
            ("max distance", round(self.max_distance, 2)),
            ("area_outliers", Direction.formatter(area_outlier_tuple)),
            ("cluster_outliers", Direction.formatter(cluster_outlier_direction_count)),
            (
                "generalized_direction",
                Direction.formatter(self.generalized_direction_counts()),
            ),
            (
                "generalized_direction (5)",
                Direction.formatter(self.generalized_direction_counts(5)),
            ),
            (
                "resolution",
                self.format_dict(self.resolution, filter_func=lambda k, v: v > 0),
            ),
            (
                "sparseness",
                self.format_dict(self.sparseness, filter_func=lambda k, v: v > 0),
            ),
        ]
        return lines

    def draw(self, ax, frame: np.ndarray) -> np.ndarray:
        frame = frame.copy()
        ax.clear()
        for obj, label in zip(self.objects, self.cluster_label):
            label = obj.name + str(label)
            frame = obj.draw(frame, label)

        for obj in self.cluster_outliers:
            label = obj.name + "(o)"
            frame = obj.draw(frame, label, (128, 128, 128))
        for obj in self.area_outliers:
            label = obj.name + "(b)"
            frame = obj.draw(frame, label, (47, 47, 47))
        ax.imshow(frame)
        ax.axis("off")
        return frame
