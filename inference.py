"""Shared inference helpers used by the CLI, realtime scripts, GUI, and comparison."""

from collections import deque

import cv2
import numpy as np

from config import BOX_PADDING_RATIO
from landmark_features import landmarks_from_mediapipe, normalize_landmarks
from preprocess_data import get_hand_crop, preprocess_single_image


def hand_bounding_box(landmarks, frame_width, frame_height, padding_ratio=BOX_PADDING_RATIO):
    """Return a padded square bounding box in pixel coordinates."""
    x_values = [point.x * frame_width for point in landmarks.landmark]
    y_values = [point.y * frame_height for point in landmarks.landmark]
    x_min, x_max = min(x_values), max(x_values)
    y_min, y_max = min(y_values), max(y_values)
    pad_x = (x_max - x_min) * padding_ratio
    pad_y = (y_max - y_min) * padding_ratio
    side = max((x_max - x_min) + 2 * pad_x, (y_max - y_min) + 2 * pad_y)
    center_x = (x_min + x_max) / 2
    center_y = (y_min + y_max) / 2
    return (
        max(0, int(center_x - side / 2)),
        max(0, int(center_y - side / 2)),
        min(frame_width, int(center_x + side / 2)),
        min(frame_height, int(center_y + side / 2)),
    )


def image_input_from_frame(frame_bgr, hand_landmarks=None, crop_mode="hand", input_size=None):
    """Build a model-ready batch from a webcam frame or raw image."""
    if crop_mode == "hand":
        if hand_landmarks is None:
            return None
        source = get_hand_crop(frame_bgr, hand_landmarks)
        if source is None or source.size == 0:
            return None
    else:
        source = frame_bgr

    processed = preprocess_single_image(
        source, tracker=None, isolate_hand=True, enhance_levels=True
    )
    if input_size is not None:
        target = tuple(int(value) for value in input_size)
        if processed.shape[1::-1] != target:
            processed = cv2.resize(processed, target, interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB).astype(np.float32)
    return np.expand_dims(rgb, axis=0)


def landmarks_input_from_frame(hand_landmarks, frame_width, frame_height):
    """Build the 63-feature batch used by the ANN."""
    if hand_landmarks is None:
        return None
    landmarks = landmarks_from_mediapipe(hand_landmarks, frame_width, frame_height)
    return np.expand_dims(normalize_landmarks(landmarks), axis=0)


def model_input_for_frame(spec, frame_bgr, hand_landmarks, crop_mode="hand"):
    """Select the correct preprocessing path for an image or landmark model."""
    if spec["kind"] == "landmarks":
        height, width = frame_bgr.shape[:2]
        return landmarks_input_from_frame(hand_landmarks, width, height)
    return image_input_from_frame(
        frame_bgr,
        hand_landmarks=hand_landmarks,
        crop_mode=crop_mode,
        input_size=spec.get("input_size"),
    )


def predict_probabilities(model, model_input):
    return model(model_input, training=False).numpy()[0]


def top_prediction(probabilities):
    index = int(np.argmax(probabilities))
    return index, float(probabilities[index])


class VoteSmoother:
    """Majority vote over recent frames with average confidence for the winner."""

    def __init__(self, window, num_classes):
        self._history = deque(maxlen=max(1, int(window)))
        self._num_classes = int(num_classes)

    def add(self, index, confidence):
        self._history.append((int(index), float(confidence)))
        votes = np.bincount(
            [entry[0] for entry in self._history], minlength=self._num_classes
        )
        winner = int(np.argmax(votes))
        matching = [score for chosen, score in self._history if chosen == winner]
        return winner, float(np.mean(matching)) if matching else 0.0

    def clear(self):
        self._history.clear()
