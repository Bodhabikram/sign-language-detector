"""Shared helpers for resolving dataset records and label files."""

import json
import os

from config import RAW_ASL_DIR

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".JPG", ".JPEG", ".PNG", ".BMP")


def path_within(path, root):
    """Return True when path is inside root, including on different drives."""
    root_abs = os.path.abspath(root)
    path_abs = os.path.abspath(path)
    try:
        return os.path.commonpath((root_abs, path_abs)) == root_abs
    except ValueError:
        return False


def resolve_raw_path(record, raw_dir=RAW_ASL_DIR):
    """Resolve the original raw image for a processed manifest record."""
    if not isinstance(record, dict):
        return None

    source = record.get("source")
    if isinstance(source, str) and source.strip():
        candidate = os.path.abspath(os.path.join(raw_dir, source))
        if path_within(candidate, raw_dir) and os.path.isfile(candidate):
            return candidate

    class_name = record.get("class_name")
    folder = os.path.join(raw_dir, class_name) if isinstance(class_name, str) else raw_dir
    image = record.get("image")
    base_name = os.path.splitext(os.path.basename(image))[0] if isinstance(image, str) else ""
    if not base_name:
        return None
    for extension in IMAGE_EXTENSIONS:
        candidate = os.path.join(folder, base_name + extension)
        if os.path.isfile(candidate):
            return candidate
    return None


def load_label_list(path):
    """Read an index-to-name label mapping as an ordered list."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Label file not found: {path}")
    with open(path, "r", encoding="utf-8") as labels_file:
        mapping = json.load(labels_file)
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError(f"Label file must be a non-empty JSON object: {path}")
    return [mapping[str(index)] for index in range(len(mapping))]
