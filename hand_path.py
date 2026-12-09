"""Hand path: the midpoint between the left and right wrists from YOLO11 pose."""
from __future__ import annotations

from pathlib import Path
import threading

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from tracking import Sample

POSE_MODEL = "yolo11s-pose.pt"  # Downloaded once from the Ultralytics assets release (~20 MB).
LEFT_WRIST, RIGHT_WRIST = 9, 10
MIN_WRIST_CONFIDENCE = 0.25

# One raw observation per frame: (x, y, confidence) or None.
RawHand = tuple[float, float, float] | None


class PoseEstimator:
    def __init__(self) -> None:
        from ultralytics import YOLO
        import torch

        if torch.get_num_threads() > 2:
            torch.set_num_threads(2)
        self.model = YOLO(POSE_MODEL, task="pose")
        self.lock = threading.Lock()
        self.previous: np.ndarray | None = None

    def reset(self) -> None:
        self.previous = None

    def predict(self, frames: list[np.ndarray]) -> list[RawHand]:
        with self.lock:
            results = self.model.predict(frames, device="cpu", imgsz=640, conf=0.25,
                                         max_det=6, verbose=False)
        return [self.pick(result) for result in results]

    def pick(self, result) -> RawHand:
        """Midpoint of both wrists of the golfer (largest person, kept consistent over time)."""
        if result.keypoints is None or result.boxes is None or not len(result.boxes):
            return None
        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        keypoints = result.keypoints.data.cpu().numpy()
        height, width = result.orig_shape
        diagonal = float(np.hypot(width, height))
        centers = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2]
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        rank = areas / max(float(areas.max()), 1.0) + 0.3 * scores
        if self.previous is not None:
            rank -= 2.0 * np.linalg.norm(centers - self.previous, axis=1) / diagonal
        person = int(np.argmax(rank))
        self.previous = centers[person]

        left, right = keypoints[person, LEFT_WRIST], keypoints[person, RIGHT_WRIST]
        confidence = float(min(left[2], right[2]))
        if confidence < MIN_WRIST_CONFIDENCE:
            return None
        return float((left[0] + right[0]) / 2), float((left[1] + right[1]) / 2), confidence


def analyze_hands(path: Path, info, estimator: PoseEstimator, progress) -> list[RawHand]:
    from video_io import open_video

    estimator.reset()
    hands: list[RawHand] = []
    with open_video(path) as capture:
        for start in range(0, info.frames, 4):
            frames = []
            for _ in range(min(4, info.frames - start)):
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError("動画の途中に読み取れないコマがありました。")
                frames.append(frame)
            hands.extend(estimator.predict(frames))
            progress(len(hands), info.frames)
    return hands


def build_hand_path(raw: list[RawHand], fps: float, width: int, height: int) -> list[Sample]:
    """Remove isolated jumps, fill short gaps and smooth the wrist midpoint."""
    count = len(raw)
    diagonal = float(np.hypot(width, height))
    points = np.full((count, 2), np.nan)
    for i, hand in enumerate(raw):
        if hand is not None:
            points[i] = hand[:2]

    # A single frame where the pose swaps to the wrong arm jumps away from its neighbours.
    valid = np.flatnonzero(~np.isnan(points[:, 0]))
    for k in range(1, len(valid) - 1):
        before, i, after = valid[k - 1:k + 2]
        if after - before > max(3, round(fps * 0.1)):
            continue
        expected = points[before] + (points[after] - points[before]) * (i - before) / (after - before)
        step = np.linalg.norm(points[after] - points[before])
        if np.linalg.norm(points[i] - expected) > max(0.05 * diagonal, 1.2 * step):
            points[i] = np.nan

    valid = np.flatnonzero(~np.isnan(points[:, 0]))
    detected = set(valid.tolist())
    if len(valid) < 2:
        return [Sample(tuple(map(int, np.rint(points[i]))), "hand") if i in detected
                else Sample(None, "missing", True) for i in range(count)]

    # Split into runs where gaps are short enough to bridge.
    max_gap = max(2, round(fps * 0.2))
    runs = np.split(valid, np.flatnonzero(np.diff(valid) > max_gap + 1) + 1)
    sigma = float(np.clip(fps / 30, 1.2, 5.0))
    result = [Sample(None, "missing", True) for _ in range(count)]
    for run in runs:
        if len(run) == 1:
            result[run[0]] = Sample(tuple(map(int, np.rint(points[run[0]]))), "hand")
            continue
        frames = np.arange(run[0], run[-1] + 1)
        filled = PchipInterpolator(run, points[run], axis=0)(frames)
        if len(frames) >= 5:
            filled = gaussian_filter1d(filled, sigma, axis=0, mode="nearest")
        filled = np.rint(np.clip(filled, [0, 0], [width - 1, height - 1])).astype(int)
        for i, point in zip(frames, filled):
            source = "hand" if i in detected else "interpolated"
            result[i] = Sample(tuple(map(int, point)), source, source != "hand")
    return result
