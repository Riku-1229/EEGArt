import cv2
import numpy as np
import random

class BrainArtCanvas:
    def __init__(self, width=800, height=800):
        self.width = width
        self.height = height
        self.canvas = np.ones((height, width, 3), dtype=np.uint8) * 255
        self.prev_point = None

    def _deviation_to_color(self, deviation, alpha_diff, beta_diff):
        norm_dev = np.clip(deviation / 1.5, 0.0, 1.0)
        hue = int(90 * (1.0 - norm_dev))
        
        if alpha_diff > beta_diff:
            hue = min(110, hue + 15)
            
        saturation = int(60 + (195 * norm_dev))
        value = 240

        hsv_color = np.uint8([[[hue, saturation, value]]])
        bgr_color = cv2.cvtColor(hsv_color, cv2.COLOR_HSV2BGR)[0][0]
        return (int(bgr_color[0]), int(bgr_color[1]), int(bgr_color[2]))

    def draw_step(self, current_point, state):
        if self.prev_point is None:
            self.prev_point = current_point
            return

        dev = state["deviation"]
        color = self._deviation_to_color(dev, state["alpha_diff"], state["beta_diff"])
        thickness = int(np.clip(12 + dev * 35, 12, 65))

        cv2.line(self.canvas, self.prev_point, current_point, color, thickness, lineType=cv2.LINE_AA)

        if state["is_blink"]:
            self.draw_blink_stamp(current_point, color)

        self.prev_point = current_point

    def draw_blink_stamp(self, center, base_color):
        cx, cy = center
        radius = random.randint(20, 45)
        overlay = self.canvas.copy()
        
        cv2.circle(overlay, (cx, cy), radius, base_color, 2, lineType=cv2.LINE_AA)
        cv2.circle(overlay, (cx, cy), int(radius * 0.4), base_color, -1, lineType=cv2.LINE_AA)
        
        for angle in range(0, 360, 45):
            rad = np.deg2rad(angle)
            x1 = int(cx + np.cos(rad) * (radius + 5))
            y1 = int(cy + np.sin(rad) * (radius + 5))
            x2 = int(cx + np.cos(rad) * (radius + 15))
            y2 = int(cy + np.sin(rad) * (radius + 15))
            cv2.line(overlay, (x1, y1), (x2, y2), base_color, 2, lineType=cv2.LINE_AA)

        alpha = 0.65
        cv2.addWeighted(overlay, alpha, self.canvas, 1 - alpha, 0, self.canvas)

    def show(self, window_name="Brainwave Art"):
        cv2.imshow(window_name, self.canvas)
        return cv2.waitKey(1) & 0xFF

    def save(self, filename="brainwave_art_result.png"):
        cv2.imwrite(filename, self.canvas)
        print(f"🎨 アート作品を '{filename}' に保存しました！")