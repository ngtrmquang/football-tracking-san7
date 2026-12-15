import cv2
import numpy as np
import supervision as sv


class PitchROIFilter:
    def __init__(self, polygon):
        self.polygon = np.array(polygon, dtype=np.int32).reshape(-1, 1, 2)

    def contains(self, point):
        x, y = float(point[0]), float(point[1])
        return cv2.pointPolygonTest(self.polygon, (x, y), False) >= 0

    def filter(self, detections):
        if len(detections) == 0:
            return detections
        feet = detections.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
        mask = np.array([self.contains(point) for point in feet], dtype=bool)
        return detections[mask]
