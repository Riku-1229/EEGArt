import numpy as np
from scipy.interpolate import splprep, splev

class SPathGenerator:
    def __init__(self, width=800, height=800, margin=120):
        self.width = width
        self.height = height
        self.margin = margin

    def generate_s_curve_points(self, total_steps=500):
        w_min, w_max = self.margin, self.width - self.margin
        h_min, h_max = self.margin, self.height - self.margin
        w_mid = self.width / 2
        h_mid = self.height / 2

        control_points = np.array([
            [w_max, h_min],
            [w_mid, h_min],
            [w_min, h_min],
            [w_min, h_mid],
            [w_mid, h_mid],
            [w_max, h_mid],
            [w_max, h_max],
            [w_mid, h_max],
            [w_min, h_max]
        ])

        tck, u = splprep([control_points[:, 0], control_points[:, 1]], s=0, k=3)
        u_new = np.linspace(0, 1, total_steps)
        x_new, y_new = splev(u_new, tck)

        return [(int(x), int(y)) for x, y in zip(x_new, y_new)]