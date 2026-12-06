"""Evaluate any trained sign-language model on its validation split."""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from config import LANDMARK_DATA_DIR
from data_loader import get_datasets, load_class_names
from landmark_features import normalize_landmarks
from model_registry import (
    get_model_spec,
    load_class_names as load_registered_class_names,
    load_model,
    model_artifacts,
    model_keys,
    validate_output,
)


def _label_indices(labels):
    values = labels.numpy() if hasattr(labels, "numpy") else np.asarray(labels)
    if values.ndim > 1:
        return np.argmax(values, axis=1)
    return values.astype(np.int64)


def load_image_data(key):
    _, val_ds = get_datasets(augment_train=False)
    if key == "cnn":
        val_ds = val_ds.map(lambda image, label: (image, tf.argmax(label, axis=-1)))
    dataset_names = load_class_names()
    registered_names = load_registered_class_names(key)
    if dataset_names != registered_names:
        print(
            "[Warning] Manifest classes do not match the model labels file. "
            "Using the labels file order."
        )
    return val_ds, registered_names


def load_landmark_data(key):
    split_path = os.path.join(LANDMARK_DATA_DIR, "val.json")
    if not os.path.isfile(split_path):
        raise FileNotFoundError(
            f"Landmark validation data not found: {split_path}. "
            "Run prepare_landmarks_dataset.py first."
        )
    with open(split_path, "r", encoding="utf-8") as split_file:
        records = json.load(split_file)
    if not records:
        raise ValueError(f"Landmark validation split is empty: {split_path}")

    class_names = load_registered_class_names(key)
    label_to_index = {name: index for index, name in enumerate(class_names)}
    features = np.stack([normalize_landmarks(record["landmarks"]) for record in records])
    labels = np.array(
        [
            record.get("label_index", label_to_index.get(record.get("label"), -1))
            for record in records
        ],
        dtype=np.int64,
    )
    if np.any(labels < 0):
        raise ValueError("A landmark record has a label that is not in the labels file.")
    num_classes = len(class_names)
    labels_onehot = tf.keras.utils.to_categorical(labels, num_classes=num_classes)
    dataset = tf.data.Dataset.from_tensor_slices((features, labels_onehot)).batch(64)
    return dataset, class_names


def save_confusion_matrices(matrix, class_names, artifacts, show_plots=False):
    row_sums = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(
        matrix,
        row_sums,
        out=np.zeros_like(matrix, dtype=float),
        where=row_sums != 0,
    )
    for path, data, title, fmt in (
        (
            artifacts["confusion_matrix"],
            matrix,
            "confusion matrix (counts)",
            "d",
        ),
        (
            artifacts["confusion_matrix_normalized"],
            normalized,
            "confusion matrix (share of each true class)",
            ".2f",
        ),
    ):
        fig, ax = plt.subplots(figsize=(16, 14))
        ConfusionMatrixDisplay(data, display_labels=class_names).plot(
            ax=ax, xticks_rotation=90, values_format=fmt, colorbar=True
        )
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(path, dpi=200, bbox_inches="tight")
        if show_plots:
            plt.show()
        plt.close(fig)
        print(f"Saved: {path}")


def save_training_curves(spec, artifacts, show_plots=False):
    history_path = spec["history_path"]
    if not os.path.isfile(history_path):
        print(f"\n[Info] No training history at {history_path}; skipping curves.")
        return
    with open(history_path, "r", encoding="utf-8") as history_file:
        history = json.load(history_file)

    stage1_epochs = history.get("stage1_epochs")
    series = (
        ("loss", "val_loss", "Model loss", "Loss"),
        ("accuracy", "val_accuracy", "Model accuracy", "Accuracy"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, (train_key, val_key, title, ylabel) in zip(axes, series):
        train_values = history.get(train_key, [])
        val_values = history.get(val_key, [])
        if train_values:
            ax.plot(range(1, len(train_values) + 1), train_values, label="train")
        if val_values:
            ax.plot(range(1, len(val_values) + 1), val_values, label="validation")
        longest = max(len(train_values), len(val_values))
        if isinstance(stage1_epochs, int) and 0 < stage1_epochs < longest:
            ax.axvline(stage1_epochs, linestyle="--", label="fine-tuning starts")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(artifacts["training_curves"], dpi=200, bbox_inches="tight")
    if show_plots:
        plt.show()
    plt.close(fig)
    print(f"Saved: {artifacts['training_curves']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=model_keys(),
        default="mobilenet",
        help="Model to evaluate (default: mobilenet)",
    )
    parser.add_argument(
        "--show-plots",
        action="store_true",
        help="Display plots after saving them",
    )
    args = parser.parse_args()

    spec = get_model_spec(args.model)
    artifacts = model_artifacts(args.model)
    os.makedirs(spec["output_dir"], exist_ok=True)

    print("=" * 64)
    print(f"EVALUATING: {spec['name']}")
    print("=" * 64)

    if spec["kind"] == "landmarks":
        val_ds, class_names = load_landmark_data(args.model)
    else:
        val_ds, class_names = load_image_data(args.model)

    model = load_model(args.model, compile_model=True)
    validate_output(model, args.model, class_names)
    print(f"Classes: {len(class_names)}")
    print(f"Model input : {model.input_shape}")
    print(f"Model output: {model.output_shape}")

    val_loss, val_accuracy = model.evaluate(val_ds, verbose=1)
    print(f"Validation loss    : {val_loss:.4f}")
    print(f"Validation accuracy: {val_accuracy * 100:.2f}%")

    true_labels, pred_labels = [], []
    for images, labels in val_ds:
        probabilities = model(images, training=False).numpy()
        pred_labels.extend(np.argmax(probabilities, axis=1))
        true_labels.extend(_label_indices(labels))
    true_labels = np.asarray(true_labels)
    pred_labels = np.asarray(pred_labels)

    if len(true_labels) == 0:
        raise ValueError("The validation split produced no samples.")

    accuracy = float(accuracy_score(true_labels, pred_labels))
    precision = float(
        precision_score(true_labels, pred_labels, average="weighted", zero_division=0)
    )
    recall = float(
        recall_score(true_labels, pred_labels, average="weighted", zero_division=0)
    )
    f1 = float(f1_score(true_labels, pred_labels, average="weighted", zero_division=0))

    if abs(accuracy - val_accuracy) > 0.005:
        print(
            f"[Warning] sklearn accuracy ({accuracy:.4f}) differs from Keras "
            f"accuracy ({val_accuracy:.4f})."
        )

    report = classification_report(
        true_labels,
        pred_labels,
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0,
    )
    print(f"\nValidation samples: {len(true_labels)}")
    print(f"Accuracy : {accuracy * 100:.2f}%")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall   : {recall * 100:.2f}%")
    print(f"F1 score : {f1 * 100:.2f}%")
    print("\n" + report)

    with open(artifacts["report"], "w", encoding="utf-8") as report_file:
        report_file.write(f"{spec['name']} Classification Report\n" + "=" * 64 + "\n\n")
        report_file.write(f"Validation loss: {val_loss:.4f}\n")
        report_file.write(f"Validation accuracy: {val_accuracy:.4f}\n")
        report_file.write(f"Accuracy : {accuracy:.4f}\n")
        report_file.write(f"Precision: {precision:.4f}\n")
        report_file.write(f"Recall: {recall:.4f}\n")
        report_file.write(f"F1 score: {f1:.4f}\n\n")
        report_file.write(report)
    print(f"Report saved to: {artifacts['report']}")

    matrix = confusion_matrix(
        true_labels, pred_labels, labels=list(range(len(class_names)))
    )
    save_confusion_matrices(matrix, class_names, artifacts, args.show_plots)
    save_training_curves(spec, artifacts, args.show_plots)

    off_diagonal = matrix.copy()
    np.fill_diagonal(off_diagonal, 0)
    pairs = [
        (off_diagonal[i, j], i, j)
        for i in range(len(class_names))
        for j in range(len(class_names))
        if off_diagonal[i, j] > 0
    ]
    pairs.sort(reverse=True)
    print("\nMost confused pairs (true -> predicted):")
    if not pairs:
        print("  none")
    for count, true_index, pred_index in pairs[:10]:
        print(
            f"  {class_names[true_index]:>8} -> "
            f"{class_names[pred_index]:<8} {count} times"
        )

    print("\nEVALUATION COMPLETE")


if __name__ == "__main__":
    main()
