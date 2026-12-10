import time
import math
import random
import numpy as np
from scipy.signal import butter, lfilter, detrend, welch
from brainflow.board_shim import BoardShim, BrainFlowInputParams, BoardIds

class EEGSensor:
    def __init__(self, board_id=BoardIds.SYNTHETIC_BOARD.value, use_demo=False):
        self.use_demo = use_demo
        self.board_id = board_id
        self.fs = 250
        self.baseline = None
        
        if not self.use_demo:
            params = BrainFlowInputParams()
            self.board = BoardShim(self.board_id, params)
            self.fs = BoardShim.get_sampling_rate(self.board_id)
            self.eeg_channels = BoardShim.get_eeg_channels(self.board_id)[:7]

    def start(self):
        if not self.use_demo:
            self.board.prepare_session()
            self.board.start_stream()
            time.sleep(2)

    def stop(self):
        if not self.use_demo:
            self.board.stop_stream()
            self.board.release_session()

    def _butter_filter(self, data, low, high, btype='band'):
        nyq = 0.5 * self.fs
        b, a = butter(4, [low/nyq, high/nyq] if btype=='band' else low/nyq, btype=btype)
        return lfilter(b, a, data)

    def _extract_metrics(self, raw_ch):
        clean_ch = detrend(raw_ch)
        blink_filt = self._butter_filter(clean_ch, 1.0, 10.0)
        is_blink = bool(np.max(np.abs(blink_filt)) > 150.0)

        eeg_filt = self._butter_filter(clean_ch, 1.0, 40.0)
        f, psd = welch(eeg_filt, self.fs, nperseg=len(eeg_filt))
        
        def get_p(l, h):
            idx = (f >= l) & (f <= h)
            return np.mean(psd[idx]) if np.any(idx) else 0.0

        alpha = get_p(8, 13)
        beta = get_p(13, 30)
        gamma = get_p(30, 45)
        
        return np.array([alpha, beta, gamma]), is_blink

    def _get_demo_metrics(self):
        t = time.time()
        alpha = 30.0 + math.sin(t * 0.8) * 20.0 + random.uniform(-3, 3)
        beta = 25.0 + math.cos(t * 1.2) * 15.0 + random.uniform(-3, 3)
        gamma = 10.0 + math.sin(t * 2.0) * 8.0 + random.uniform(-2, 2)
        is_blink = random.random() < 0.08
        return np.array([alpha, beta, gamma]), is_blink

    def record_baseline(self, duration=10):
        print(f"🧘 ベースライン測定中（{duration}秒間）... リラックスして一点を見つめてください。")
        samples = []
        start_time = time.time()
        
        while time.time() - start_time < duration:
            if self.use_demo:
                metrics, _ = self._get_demo_metrics()
                samples.append(metrics)
            else:
                data = self.board.get_current_board_data(self.fs * 2)
                if data.shape[1] >= self.fs * 2:
                    metrics, _ = self._extract_metrics(data[self.eeg_channels[0]])
                    samples.append(metrics)
            time.sleep(0.2)
            
        self.baseline = np.mean(samples, axis=0)
        print(f"✅ ベースライン確定: Alpha={self.baseline[0]:.1f}, Beta={self.baseline[1]:.1f}, Gamma={self.baseline[2]:.1f}")

    def get_current_state(self):
        if self.baseline is None:
            raise ValueError("先に record_baseline() を実行してください。")

        if self.use_demo:
            current, is_blink = self._get_demo_metrics()
        else:
            data = self.board.get_current_board_data(self.fs * 2)
            if data.shape[1] < self.fs * 2:
                return None
            current, is_blink = self._extract_metrics(data[self.eeg_channels[0]])

        diff = current - self.baseline
        deviation = np.linalg.norm(diff / (self.baseline + 1e-6))
        
        return {
            "deviation": float(deviation),
            "alpha_diff": float(diff[0]),
            "beta_diff": float(diff[1]),
            "is_blink": is_blink
        }