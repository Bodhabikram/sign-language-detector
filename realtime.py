"""Realtime webcam recognition with any of the three trained models."""

import argparse

import cv2
import mediapipe as mp

from config import CAMERA_INDEX, CONFIDENCE_THRESHOLD, SMOOTHING_WINDOW
from inference import (
    VoteSmoother,
    hand_bounding_box,
    model_input_for_frame,
    predict_probabilities,
    top_prediction,
)
from model_registry import (
    get_model_spec,
    load_class_names,
    load_model,
    model_keys,
    validate_output,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=model_keys(),
        default="mobilenet",
        help="Model used for recognition (default: mobilenet)",
    )
    parser.add_argument("--camera-index", type=int, default=CAMERA_INDEX)
    parser.add_argument("--confidence", type=float, default=CONFIDENCE_THRESHOLD)
    parser.add_argument(
        "--crop-mode",
        choices=("hand", "full"),
        default="hand",
        help="Image-model input: detected hand crop or full frame",
    )
    parser.add_argument("--no-landmarks", action="store_true")
    parser.add_argument(
        "--window",
        type=int,
        default=SMOOTHING_WINDOW,
        help="Majority-vote window size",
    )
    args = parser.parse_args()
    if not 0.0 <= args.confidence <= 1.0:
        parser.error("--confidence must be between 0 and 1")
    if args.window < 1:
        parser.error("--window must be at least 1")

    spec = get_model_spec(args.model)
    class_names = load_class_names(args.model)
    model = load_model(args.model, compile_model=False)
    validate_output(model, args.model, class_names)
    print(f"Loaded {spec['name']}. Press 'q' to quit.")

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    capture = cv2.VideoCapture(args.camera_index)
    if not capture.isOpened():
        hands.close()
        raise RuntimeError(f"Could not open webcam index {args.camera_index}.")

    smoother = VoteSmoother(args.window, len(class_names))
    crop_mode = "hand" if spec["kind"] == "landmarks" else args.crop_mode
    window_name = f"ASL - {spec['name']}"

    try:
        while True:
            success, frame = capture.read()
            if not success or frame is None:
                print("Failed to read a frame from the webcam.")
                break

            frame_height, frame_width = frame.shape[:2]
            results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            hand_landmarks = (
                results.multi_hand_landmarks[0] if results.multi_hand_landmarks else None
            )
            label = None
            confidence = 0.0

            if hand_landmarks is not None:
                model_input = model_input_for_frame(
                    spec, frame, hand_landmarks, crop_mode=crop_mode
                )
                if model_input is not None:
                    probabilities = predict_probabilities(model, model_input)
                    index, confidence = top_prediction(probabilities)
                    index, confidence = smoother.add(index, confidence)
                    label = class_names[index]

                if not args.no_landmarks:
                    mp_drawing.draw_landmarks(
                        frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
                    )
                    left, top, right, bottom = hand_bounding_box(
                        hand_landmarks, frame_width, frame_height
                    )
                    color = (
                        (40, 200, 100)
                        if confidence >= args.confidence
                        else (0, 165, 255)
                    )
                    cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            else:
                smoother.clear()

            if label is None:
                display = "No hand detected"
                color = (0, 0, 255)
            else:
                suffix = "" if confidence >= args.confidence else " ?"
                display = f"{label} ({confidence * 100:.1f}%){suffix}"
            cv2.putText(
                frame,
                display,
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1,
                color,
                3,
                cv2.LINE_AA,
            )
            cv2.imshow(window_name, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()
        hands.close()

    print("Stopped.")


if __name__ == "__main__":
    main()
