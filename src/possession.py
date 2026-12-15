import numpy as np

from src import config


class PossessionTracker:
    def __init__(self, max_distance=config.POSSESSION_DISTANCE, n_teams=2):
        self.max_distance = max_distance
        self.current_team = None
        self.frame_counts = np.zeros(n_teams)

    def update(self, ball_point, feet_points, teams):
        ball_point = np.asarray(ball_point, dtype=float)
        has_ball = not np.isnan(ball_point).any()

        if has_ball and len(feet_points) > 0:
            distances = np.linalg.norm(np.asarray(feet_points) - ball_point, axis=1)
            nearest = int(np.argmin(distances))
            if distances[nearest] < self.max_distance and teams[nearest] >= 0:
                self.current_team = int(teams[nearest])

        if self.current_team is not None:
            self.frame_counts[self.current_team] += 1
        return self.current_team

    def percentages(self):
        total = self.frame_counts.sum()
        if total == 0:
            return np.zeros_like(self.frame_counts)
        return self.frame_counts / total * 100
