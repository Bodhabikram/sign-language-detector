"""Central registry for the three supported sign-language models."""

import os

from config import (
    CNN_DIR,
    CNN_HISTORY_PATH,
    CNN_LABELS_PATH,
    CNN_MODEL_PATH,
    IMG_SIZE,
    LABELS_PATH,
    LANDMARK_HISTORY_PATH,
    LANDMARK_LABELS_PATH,
    LANDMARK_MODEL_PATH,
    MODEL_PATH,
    MODELS_DIR,
    MOBILENET_HISTORY_PATH,
)
from dataset_utils import load_label_list

MODEL_SPECS = {
    "mobilenet": {
        "name": "MobileNetV2",
        "kind": "image",
        "model_path": MODEL_PATH,
        "labels_path": LABELS_PATH,
        "history_path": MOBILENET_HISTORY_PATH,
        "output_dir": MODELS_DIR,
        "report_prefix": "mobilenetv2",
        "input_size": (IMG_SIZE, IMG_SIZE),
        "train_hint": "python main.py train mobilenet",
    },
    "cnn": {
        "name": "3-layer CNN",
        "kind": "image",
        "model_path": CNN_MODEL_PATH,
        "labels_path": CNN_LABELS_PATH,
        "history_path": CNN_HISTORY_PATH,
        "output_dir": CNN_DIR,
        "report_prefix": "cnn",
        "input_size": (IMG_SIZE, IMG_SIZE),
        "train_hint": "python main.py train cnn",
    },
    "landmarks": {
        "name": "Landmarks + ANN",
        "kind": "landmarks",
        "model_path": LANDMARK_MODEL_PATH,
        "labels_path": LANDMARK_LABELS_PATH,
        "history_path": LANDMARK_HISTORY_PATH,
        "output_dir": MODELS_DIR,
        "report_prefix": "landmarks",
        "feature_dim": 63,
        "train_hint": (
            "python main.py prepare-landmarks && python main.py train landmarks"
        ),
    },
}


def model_keys():
    return tuple(MODEL_SPECS)


def get_model_spec(key):
    key = str(key).strip().lower()
    if key not in MODEL_SPECS:
        raise ValueError(f"Unknown model '{key}'. Choose from: {', '.join(model_keys())}")
    return MODEL_SPECS[key]


def load_class_names(key):
    return load_label_list(get_model_spec(key)["labels_path"])


def model_artifacts(key):
    spec = get_model_spec(key)
    prefix = spec["report_prefix"]
    output_dir = spec["output_dir"]
    return {
        "model": spec["model_path"],
        "labels": spec["labels_path"],
        "history": spec["history_path"],
        "report": os.path.join(output_dir, f"{prefix}_classification_report.txt"),
        "confusion_matrix": os.path.join(output_dir, f"{prefix}_confusion_matrix.png"),
        "confusion_matrix_normalized": os.path.join(
            output_dir, f"{prefix}_confusion_matrix_normalized.png"
        ),
        "training_curves": os.path.join(output_dir, f"{prefix}_training_curves.png"),
    }


def require_model(key):
    spec = get_model_spec(key)
    for label, path in (("model", spec["model_path"]), ("labels", spec["labels_path"])):
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"{spec['name']} {label} file not found: {path}. "
                f"Train it first with: {spec['train_hint']}"
            )
    return spec


def load_model(key, compile_model=False):
    import tensorflow as tf

    spec = require_model(key)
    return tf.keras.models.load_model(
        spec["model_path"], compile=compile_model
    )


def validate_output(model, key, class_names):
    output_shape = getattr(model, "output_shape", None)
    if not output_shape or output_shape[-1] is None:
        return
    if output_shape[-1] != len(class_names):
        raise ValueError(
            f"{get_model_spec(key)['name']} has {output_shape[-1]} outputs but "
            f"its label file has {len(class_names)} classes. Retrain the model."
        )
