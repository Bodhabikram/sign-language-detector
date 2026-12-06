"""Compare MobileNetV2, 3-layer CNN, and Landmarks+ANN on the same raw validation images."""

import argparse
import json
import os
import time

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)

from config import DATASET_MANIFEST_PATH, MODELS_DIR
from dataset_utils import load_label_list, resolve_raw_path
from extract_landmarks import detect_landmarks
from inference import image_input_from_frame
from landmark_features import NO_HAND_LABEL, normalize_landmarks
from model_registry import get_model_spec, model_keys

REPORT_PATH = os.path.join(MODELS_DIR, "model_comparison_report.txt")
RESULTS_PATH = os.path.join(MODELS_DIR, "model_comparison.json")


def load_pair(model_path=None, labels_path=None, key=None):
    spec = get_model_spec(key)
    model_path = model_path or spec["model_path"]
    labels_path = labels_path or spec["labels_path"]
    if not os.path.isfile(model_path) or not os.path.isfile(labels_path):
        return None
    model = tf.keras.models.load_model(model_path, compile=False)
    return model, load_label_list(labels_path), spec


def summarize(name, true_names, pred_names, classes, extra=None):
    class_to_index = {class_name: index for index, class_name in enumerate(classes)}
    y_true = np.array([class_to_index[name] for name in true_names])
    y_pred = np.array([class_to_index[name] for name in pred_names])
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_weighted": float(
            precision_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "recall_weighted": float(
            recall_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "samples": int(len(y_true)),
    }
    if extra:
        metrics.update(extra)
    metrics["report"] = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(classes))),
        target_names=classes,
        zero_division=0,
    )
    print(
        f"  {name:<20} acc={metrics['accuracy'] * 100:5.2f}%  "
        f"f1_weighted={metrics['f1_weighted'] * 100:5.2f}%"
    )
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="val", choices=("train", "val"))
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional limit for a quicker comparison",
    )
    parser.add_argument(
        "--models",
        default=",".join(model_keys()),
        help="Comma-separated subset of: " + ",".join(model_keys()),
    )
    parser.add_argument(
        "--crop-mode",
        choices=("hand", "full"),
        default="hand",
        help="Image-model input: detected hand crop or full frame",
    )
    for key in model_keys():
        parser.add_argument(f"--{key}-model", default=None)
        parser.add_argument(f"--{key}-labels", default=None)
    args = parser.parse_args()

    selected = {item.strip().lower() for item in args.models.split(",")}
    unknown = selected - set(model_keys())
    if unknown:
        parser.error(f"Unknown model(s): {', '.join(sorted(unknown))}")

    overrides = {
        key: (getattr(args, f"{key}_model"), getattr(args, f"{key}_labels"))
        for key in model_keys()
    }
    models = {}
    for key in model_keys():
        if key not in selected:
            continue
        pair = load_pair(*overrides[key], key=key)
        if pair is not None:
            models[key] = pair

    if not models:
        raise FileNotFoundError(
            "No trained models found. Train at least one model before comparing."
        )

    with open(DATASET_MANIFEST_PATH, "r", encoding="utf-8") as manifest_file:
        manifest = json.load(manifest_file)
    classes = list(manifest["classes"])
    records = list(manifest["splits"][args.split])

    if args.max_samples is not None:
        if args.max_samples < 1:
            parser.error("--max-samples must be at least 1")
        if args.max_samples < len(records):
            rng = np.random.default_rng(42)
            indices = rng.choice(len(records), size=args.max_samples, replace=False)
            records = [records[index] for index in sorted(indices)]

    print(f"Comparing on {len(records)} '{args.split}' raw images")
    print(f"Models: {', '.join(get_model_spec(key)['name'] for key in models)}")
    print(f"Image-model crop mode: {args.crop_mode}\n")

    hands = mp.solutions.hands.Hands(
        static_image_mode=True, max_num_hands=1, min_detection_confidence=0.6
    )
    true_names = {key: [] for key in models}
    pred_names = {key: [] for key in models}
    landmark_detected = []
    start_time = time.time()
    skipped = 0

    try:
        for index, record in enumerate(records, 1):
            raw_path = resolve_raw_path(record)
            if raw_path is None:
                skipped += 1
                continue
            image = cv2.imread(raw_path)
            if image is None:
                skipped += 1
                continue
            ground_truth = record["class_name"]
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            detection = hands.process(rgb)
            hand_landmarks = (
                detection.multi_hand_landmarks[0]
                if detection.multi_hand_landmarks
                else None
            )

            image_batches = {}
            for key in models:
                if get_model_spec(key)["kind"] != "image":
                    continue
                image_batches[key] = image_input_from_frame(
                    image,
                    hand_landmarks=hand_landmarks,
                    crop_mode=args.crop_mode,
                    input_size=get_model_spec(key)["input_size"],
                )

            for key, (model, labels, spec) in models.items():
                predicted = None
                if spec["kind"] == "landmarks":
                    landmarks = detect_landmarks(hands, image)
                    if landmarks is not None:
                        landmark_detected.append(1)
                        features = np.expand_dims(normalize_landmarks(landmarks), axis=0)
                        probabilities = model(features, training=False).numpy()[0]
                        predicted = labels[int(np.argmax(probabilities))]
                    else:
                        landmark_detected.append(0)
                else:
                    image_batch = image_batches.get(key)
                    if image_batch is not None:
                        probabilities = model(image_batch, training=False).numpy()[0]
                        predicted = labels[int(np.argmax(probabilities))]

                if predicted not in classes:
                    predicted = NO_HAND_LABEL if NO_HAND_LABEL in classes else classes[0]
                true_names[key].append(ground_truth)
                pred_names[key].append(predicted)

            if index % 250 == 0:
                print(f"  processed {index}/{len(records)} images")
    finally:
        hands.close()

    if skipped:
        print(f"Skipped {skipped} records with no resolvable raw image.")

    print("\n" + "=" * 64)
    print(
        f"MODEL COMPARISON ({args.split} split, crop={args.crop_mode}, "
        f"{len(next(iter(true_names.values())))} samples)"
    )
    print("=" * 64)
    results = {}
    for key in models:
        name = get_model_spec(key)["name"]
        if not true_names[key]:
            print(f"  {name:<20} no usable samples; skipped")
            continue
        extra = None
        if get_model_spec(key)["kind"] == "landmarks":
            detected = np.array(landmark_detected)
            detected_true = [
                truth for truth, flag in zip(true_names[key], detected) if flag
            ]
            detected_pred = [
                prediction for prediction, flag in zip(pred_names[key], detected) if flag
            ]
            extra = {"hand_detection_rate": float(detected.mean()) if len(detected) else 0.0}
            if detected_true:
                extra["accuracy_on_detected"] = float(
                    accuracy_score(detected_true, detected_pred)
                )
        results[name] = summarize(
            name, true_names[key], pred_names[key], classes, extra
        )

    os.makedirs(MODELS_DIR, exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as results_file:
        json.dump(results, results_file, indent=2, default=float)
    with open(REPORT_PATH, "w", encoding="utf-8") as report_file:
        for name, metrics in results.items():
            report_file.write(
                f"\n{'=' * 64}\n{name}\n{'=' * 64}\n"
                f"Accuracy: {metrics['accuracy']:.4f}\n"
                f"Precision (weighted): {metrics['precision_weighted']:.4f}\n"
                f"Recall (weighted): {metrics['recall_weighted']:.4f}\n"
                f"F1 (weighted): {metrics['f1_weighted']:.4f}\n"
                f"F1 (macro): {metrics['f1_macro']:.4f}\n"
            )
            if "hand_detection_rate" in metrics:
                report_file.write(
                    f"Hand detection rate: {metrics['hand_detection_rate']:.4f}\n"
                )
            if "accuracy_on_detected" in metrics:
                report_file.write(
                    f"Accuracy on detected hands: {metrics['accuracy_on_detected']:.4f}\n"
                )
            report_file.write(f"\n{metrics['report']}\n")

    print(f"\nResults saved to: {RESULTS_PATH}")
    print(f"Full report saved to: {REPORT_PATH}")
    print(f"Comparison finished in {(time.time() - start_time) / 60:.1f} minutes.")


if __name__ == "__main__":
    main()
