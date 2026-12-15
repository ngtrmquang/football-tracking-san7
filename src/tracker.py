import numpy as np
import supervision as sv
import yaml
from ultralytics.engine.results import Boxes
from ultralytics.trackers.bot_sort import BOTSORT
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import IterableSimpleNamespace
from ultralytics.utils.checks import check_yaml


def load_tracker_config(file_name):
    with open(check_yaml(file_name)) as file:
        return IterableSimpleNamespace(**yaml.safe_load(file))


def create_ocsort():
    try:
        from boxmot import OcSort
    except ImportError:
        from boxmot import OCSORT as OcSort
    return OcSort()


def empty_tracks():
    return sv.Detections(
        xyxy=np.empty((0, 4), dtype=np.float32),
        confidence=np.empty(0, dtype=np.float32),
        class_id=np.empty(0, dtype=int),
        tracker_id=np.empty(0, dtype=int),
    )


class PlayerTracker:
    def __init__(self, method, frame_rate=30):
        self.method = method
        frame_rate = int(round(frame_rate))

        if method == "bytetrack":
            self.tracker = BYTETracker(load_tracker_config("bytetrack.yaml"), frame_rate=frame_rate)
        elif method == "botsort":
            self.tracker = BOTSORT(load_tracker_config("botsort.yaml"), frame_rate=frame_rate)
        elif method == "ocsort":
            self.tracker = create_ocsort()
        else:
            raise ValueError(f"Unknown tracker: {method}")

    def update(self, detections, frame):
        if len(detections) == 0:
            return empty_tracks()

        dets = np.column_stack([detections.xyxy, detections.confidence, detections.class_id]).astype(np.float32)

        if self.method == "ocsort":
            tracks = self.tracker.update(dets, frame)
        else:
            tracks = self.tracker.update(Boxes(dets, frame.shape[:2]), frame)

        tracks = np.asarray(tracks, dtype=np.float32).reshape(-1, 8)
        if len(tracks) == 0:
            return empty_tracks()

        return sv.Detections(
            xyxy=tracks[:, :4],
            confidence=tracks[:, 5],
            class_id=tracks[:, 6].astype(int),
            tracker_id=tracks[:, 4].astype(int),
        )
