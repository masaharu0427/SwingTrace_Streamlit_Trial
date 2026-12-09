"""Hand path: the point midway between the left and right hands.

The SwingTrace model detects the grip (both hands together) directly; its box center is the
primary measurement. Wrists from YOLO11 pose fill frames where the grip is not detected.
"""
from __future__ import annotations

from pathlib import Path
import threading

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

from tracking import Detection, Sample

POSE_MODEL = "yolo11s-pose.pt"  # Downloaded once from the Ultralytics assets release (~20 MB).
LEFT_WRIST, RIGHT_WRIST = 9, 10
GRIP_MIN = 0.35
WRIST_MIN = 0.5
STRENGTH = 8.0
SMOOTH_ARC = 1.0
FAST_SPEED = 0.3  # image diagonals per second

# Per frame: (left x, left y, left conf, right x, right y, right conf) or None.
RawHand = tuple[float, float, float, float, float, float] | None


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
        """Both wrists of the golfer (largest person, kept consistent over time)."""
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
        return tuple(float(v) for v in (*left[:3], *right[:3]))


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


def wrist_candidates(hand: RawHand) -> list[tuple[np.ndarray, float, bool]]:
    """(point, weight, is_midpoint). A single wrist is used only when the other is hidden."""
    if hand is None or len(hand) != 6:
        return []
    lx, ly, lc, rx, ry, rc = hand
    if lc >= WRIST_MIN and rc >= WRIST_MIN:
        return [(np.array([(lx + rx) / 2, (ly + ry) / 2]), 0.45 * min(lc, rc), True)]
    single = [(np.array([x, y]), 0.15 * c, False) for x, y, c in ((lx, ly, lc), (rx, ry, rc)) if c >= 0.65]
    return single


def smooth(observed: np.ndarray, weights: np.ndarray, fps: float, diagonal: float,
           *, strength_scale: float = 1.0, adaptive: bool = True,
           breaks: tuple[int, ...] = ()) -> np.ndarray:
    """Robust Whittaker smoother whose stiffness drops where the hands move fast.

    Slow phases (address, top) lose the frame-to-frame zigzag of the detections, while the
    fast downswing keeps its shape instead of being cut short.
    """
    count = len(observed)
    if count < 4:
        return observed.copy()
    strength = STRENGTH * strength_scale * max(fps / 30, 0.5) ** 4
    second = diags([1., -2., 1.], [0, 1, 2], shape=(count - 2, count), format="csc")
    # A break lets the curve turn sharply there (the top of the swing).
    cut = np.ones(count - 2)
    for frame in breaks:
        if 1 <= frame < count - 1:
            cut[frame - 1] = 0
    values = np.nan_to_num(observed)
    current = weights.copy()
    stiffness = np.ones(count - 2)
    fitted = values
    for step in range(4):
        penalty = strength * (second.T @ diags(stiffness * cut) @ second)
        system = penalty + diags(current + 1e-9, format="csc")
        fitted = spsolve(system, current[:, None] * values)
        residual = np.linalg.norm(fitted - values, axis=1)
        current = weights * np.clip(0.012 * diagonal / np.maximum(residual, 1e-6), 0.05, 1.0)
        if step == 0 and adaptive:
            speed = np.linalg.norm(np.diff(fitted, axis=0), axis=1) * fps / diagonal
            speed = np.maximum(speed[:-1], speed[1:])
            stiffness = 1 / (1 + (speed / FAST_SPEED) ** 2)
    return fitted


def build_hand_path(raw: list[RawHand] | None, detections: list[Detection],
                    fps: float, width: int, height: int, top: int | None = None) -> list[Sample]:
    count = len(detections)
    diagonal = float(np.hypot(width, height))
    raw = raw if raw is not None and len(raw) == count else [None] * count

    grips: list[list[tuple[np.ndarray, float]]] = [
        [(np.asarray(point, float), score) for point, score in getattr(d, "grips", ()) if score >= GRIP_MIN]
        for d in detections
    ]
    wrists = [wrist_candidates(hand) for hand in raw]

    # The wrist midpoint sits a little below the grip center; shift it by the nearby offset.
    pairs = [(i, grips[i][0][0] - w[0][0]) for i, w in enumerate(wrists)
             if grips[i] and w and w[0][2] and np.linalg.norm(grips[i][0][0] - w[0][0]) < 0.08 * diagonal]
    window = max(3, round(fps * 0.5))

    def offset(i: int) -> np.ndarray:
        near = [delta for j, delta in pairs if abs(j - i) <= window]
        return np.median(near, axis=0) if near else np.zeros(2)

    candidates: list[list[tuple[np.ndarray, float]]] = []
    for i in range(count):
        options = [(p, 1.6 * min(1.0, s / 0.6)) for p, s in grips[i]]
        options += [(p + offset(i), w) for p, w, _ in wrists[i]]
        candidates.append(options)

    # First guess: best candidate per frame; then choose the candidate that agrees with the curve.
    observed = np.full((count, 2), np.nan)
    weights = np.zeros(count)
    for i, options in enumerate(candidates):
        if options:
            point, weight = max(options, key=lambda option: option[1])
            observed[i], weights[i] = point, weight
    gate = 0.07 * diagonal
    for _ in range(2):
        fitted = smooth(observed, weights, fps, diagonal) if weights.any() else observed
        for i, options in enumerate(candidates):
            close = [(p, w) for p, w in options if np.linalg.norm(p - fitted[i]) <= gate]
            if close:
                observed[i], weights[i] = min(close, key=lambda o: np.linalg.norm(o[0] - fitted[i]) / o[1])
            else:
                observed[i], weights[i] = np.nan, 0.0

    known = np.flatnonzero(weights > 0)
    result = [Sample(None, "missing", True) for _ in range(count)]
    if len(known) < 2:
        return result
    # Final curve: one clean arc for the backswing and one for the downswing, joined at the top.
    if top is None or not 2 <= top < count - 2:
        fitted_rough = smooth(observed, weights, fps, diagonal)
        start = int(known[0])
        stop = start + max(3, round((int(known[-1]) - start) * 0.6))
        top = start + int(np.argmin(fitted_rough[start:stop + 1, 1]))
    fitted = smooth(observed, weights, fps, diagonal, strength_scale=SMOOTH_ARC,
                    breaks=(top,))
    max_gap = max(2, round(fps * 0.25))
    runs = np.split(known, np.flatnonzero(np.diff(known) > max_gap + 1) + 1)
    for run in runs:
        if len(run) < 3:
            continue
        for i in range(run[0], run[-1] + 1):
            point = np.rint(np.clip(fitted[i], [0, 0], [width - 1, height - 1])).astype(int)
            source = "hand" if weights[i] > 0 else "interpolated"
            result[i] = Sample(tuple(map(int, point)), source, source != "hand")
    return result


def cut_after_impact(path: list[Sample], top: int | None, fps: float) -> list[Sample]:
    """Stop shortly after impact (lowest hand position after the top).

    After impact the arms cross and the hands go behind the body, so the follow-through is
    the least reliable part of the hand path.
    """
    points = [(i, sample.point[1]) for i, sample in enumerate(path) if sample.point is not None]
    if not points:
        return path
    if top is None or top < points[0][0]:
        top = min(points[:max(1, round(len(points) * 0.6))], key=lambda item: item[1])[0]
    window = [item for item in points if top < item[0] <= top + round(fps * 0.8)]
    if not window:
        return path
    impact = max(window, key=lambda item: item[1])[0]
    stop = impact + max(1, round(fps * 0.1))
    return [sample if i <= stop else Sample(None, "excluded") for i, sample in enumerate(path)]
