from collections import Counter, defaultdict

import cv2
import numpy as np
from sklearn.cluster import KMeans

GRASS_LOWER = np.array([35, 40, 40])
GRASS_UPPER = np.array([85, 255, 255])
MIN_PIXELS = 10


def extract_jersey_color(frame, box):
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1

    top = max(int(y1 + 0.15 * height), 0)
    bottom = max(int(y1 + 0.50 * height), 0)
    left = max(int(x1 + 0.25 * width), 0)
    right = max(int(x1 + 0.75 * width), 0)

    crop = frame[top:bottom, left:right]
    if crop.size == 0:
        return np.full(3, np.nan)

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    grass = cv2.inRange(hsv, GRASS_LOWER, GRASS_UPPER) > 0
    pixels = crop[~grass]

    if len(pixels) < MIN_PIXELS:
        return np.full(3, np.nan)
    return pixels.mean(axis=0)


class TeamClassifier:
    def __init__(self, n_teams=2):
        self.n_teams = n_teams
        self.kmeans = KMeans(n_clusters=n_teams, n_init=10, random_state=42)

    def fit(self, colors):
        colors = np.asarray(colors, dtype=float)
        valid = colors[~np.isnan(colors).any(axis=1)]
        self.kmeans.fit(valid)
        return self

    def predict(self, colors):
        colors = np.asarray(colors, dtype=float).reshape(-1, 3)
        teams = np.full(len(colors), -1, dtype=int)
        valid = ~np.isnan(colors).any(axis=1)
        if valid.any():
            teams[valid] = self.kmeans.predict(colors[valid])
        return teams

    def assign_tracks(self, track_ids, colors):
        votes = defaultdict(Counter)
        for track_id, team in zip(track_ids, self.predict(colors)):
            if team >= 0:
                votes[int(track_id)][int(team)] += 1
        return {track_id: counter.most_common(1)[0][0] for track_id, counter in votes.items()}
