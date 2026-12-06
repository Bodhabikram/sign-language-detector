"""Single entry point for preparing, training, evaluating, and using all models."""

import argparse
import os
import subprocess
import sys

from config import (
    BASE_DIR,
    DATASET_MANIFEST_PATH,
    LANDMARK_DATA_DIR,
    RAW_ASL_DIR,
)
from model_registry import get_model_spec, model_artifacts, model_keys

TRAIN_SCRIPTS = {
    "mobilenet": "train_model.py",
    "cnn": os.path.join("cnn_model", "train_cnn.py"),
    "landmarks": "train_landmarks_ann.py",
}


def add_passthrough(parser):
    parser.add_argument("extra", nargs=argparse.REMAINDER)


def run_script(script, extra):
    script_path = os.path.join(BASE_DIR, script)
    if not os.path.isfile(script_path):
        raise FileNotFoundError(f"Script not found: {script_path}")
    return subprocess.run([sys.executable, script_path, *extra], cwd=BASE_DIR).returncode


def doctor():
    print("=" * 64)
    print("PROJECT STATUS")
    print("=" * 64)

    checks = [
        ("Raw dataset", RAW_ASL_DIR, os.path.isdir(RAW_ASL_DIR)),
        ("Processed manifest", DATASET_MANIFEST_PATH, os.path.isfile(DATASET_MANIFEST_PATH)),
        ("Landmark dataset", LANDMARK_DATA_DIR, os.path.isdir(LANDMARK_DATA_DIR)),
    ]
    for label, path, exists in checks:
        print(f"{label:<20} {'OK' if exists else 'MISSING':<8} {path}")

    print()
    for key in model_keys():
        spec = get_model_spec(key)
        artifacts = model_artifacts(key)
        missing = [
            artifacts[field]
            for field in ("model", "labels")
            if not os.path.isfile(artifacts[field])
        ]
        status = "READY" if not missing else "NOT READY"
        print(f"{spec['name']:<20} {status:<8} {spec['model_path']}")
        for path in missing:
            print(f"  missing: {path}")
        if missing:
            print(f"  train with: {spec['train_hint']}")

    print("\nSuggested order for a fresh setup:")
    print("  1. python main.py preprocess")
    print("  2. python main.py prepare-landmarks")
    print("  3. python main.py train mobilenet")
    print("  4. python main.py train cnn")
    print("  5. python main.py train landmarks")
    print("  6. python main.py evaluate --model mobilenet")
    print("  7. python main.py gui")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    preprocess = subparsers.add_parser(
        "preprocess", help="Build the processed image dataset from raw images"
    )
    add_passthrough(preprocess)

    prepare_landmarks = subparsers.add_parser(
        "prepare-landmarks", help="Extract landmarks aligned with the processed manifest"
    )
    add_passthrough(prepare_landmarks)

    extract_landmarks = subparsers.add_parser(
        "extract-landmarks", help="Standalone raw-image landmark extraction"
    )
    add_passthrough(extract_landmarks)

    train = subparsers.add_parser("train", help="Train one of the three models")
    train.add_argument("model", choices=model_keys())
    add_passthrough(train)

    evaluate = subparsers.add_parser(
        "evaluate", help="Evaluate a trained model on its validation split"
    )
    add_passthrough(evaluate)

    compare = subparsers.add_parser(
        "compare", help="Compare all trained models on the same images"
    )
    add_passthrough(compare)

    detect = subparsers.add_parser(
        "detect", help="Realtime webcam recognition with a chosen model"
    )
    add_passthrough(detect)

    gui = subparsers.add_parser("gui", help="Launch the desktop application")
    add_passthrough(gui)

    subparsers.add_parser("doctor", help="Show dataset and model readiness")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "doctor":
        doctor()
        return 0
    if args.command == "preprocess":
        return run_script("preprocess_data.py", args.extra)
    if args.command == "prepare-landmarks":
        return run_script("prepare_landmarks_dataset.py", args.extra)
    if args.command == "extract-landmarks":
        return run_script("extract_landmarks.py", args.extra)
    if args.command == "train":
        return run_script(TRAIN_SCRIPTS[args.model], args.extra)
    if args.command == "evaluate":
        return run_script("evaluate_model.py", args.extra)
    if args.command == "compare":
        return run_script("compare_models.py", args.extra)
    if args.command == "detect":
        return run_script("realtime.py", args.extra)
    if args.command == "gui":
        return run_script("gui.py", args.extra)
    parser.error(f"Unknown command: {args.command}")


if __name__ == "__main__":
    sys.exit(main())
