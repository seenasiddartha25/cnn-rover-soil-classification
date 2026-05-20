import os
import random
import shutil
from pathlib import Path

import cv2

RAW_DIR = Path("data/earth/raw/CyAUG-Dataset")
PROCESSED_DIR = Path("data/earth/processed_soiltypes")


IMG_SIZE = (224, 224)
RANDOM_SEED = 42

TRAIN_SPLIT = 0.7
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in VALID_EXTENSIONS


def collect_image_paths():
    all_images = []
    class_names = []

    for class_dir in RAW_DIR.iterdir():
        if class_dir.is_dir():
            class_name = class_dir.name
            class_names.append(class_name)
            for img_path in class_dir.glob("**/*"):
                if img_path.is_file() and is_image_file(img_path):
                    all_images.append((img_path, class_name))

    if not all_images:
        raise RuntimeError(f"No images found in {RAW_DIR}. Check your dataset structure.")

    class_names = sorted(list(set(class_names)))
    print(f"Found classes: {class_names}")
    print(f"Total images found: {len(all_images)}")

    return all_images, class_names


def prepare_output_dirs(class_names):
    if PROCESSED_DIR.exists():
        print(f"[INFO] Removing existing processed directory: {PROCESSED_DIR}")
        shutil.rmtree(PROCESSED_DIR)

    for split in ["train", "val", "test"]:
        for cls in class_names:
            out_dir = PROCESSED_DIR / split / cls
            out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Created processed directory structure under: {PROCESSED_DIR}")


def split_dataset(all_images):
    random.seed(RANDOM_SEED)

    images_by_class = {}
    for img_path, cls in all_images:
        images_by_class.setdefault(cls, []).append(img_path)

    train_set = []
    val_set = []
    test_set = []

    for cls, paths in images_by_class.items():
        paths = list(paths)
        random.shuffle(paths)

        n_total = len(paths)
        n_train = int(n_total * TRAIN_SPLIT)
        n_val = int(n_total * VAL_SPLIT)
        n_test = n_total - n_train - n_val

        cls_train = paths[:n_train]
        cls_val = paths[n_train:n_train + n_val]
        cls_test = paths[n_train + n_val:]

        train_set.extend([(p, cls) for p in cls_train])
        val_set.extend([(p, cls) for p in cls_val])
        test_set.extend([(p, cls) for p in cls_test])

        print(f"[CLASS {cls}] total={n_total}, train={len(cls_train)}, val={len(cls_val)}, test={len(cls_test)}")

    return {
        "train": train_set,
        "val": val_set,
        "test": test_set
    }


def process_and_save_image(src_path: Path, dst_path: Path):
    img = cv2.imread(str(src_path))
    if img is None:
        print(f"Could not read image: {src_path}")
        return

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_AREA)

    dst_path = dst_path.with_suffix(".jpg")
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(dst_path), img_bgr)


def main():
    print("Earth Dataset Preprocessing")
    print(f"Raw dir: {RAW_DIR.resolve()}")
    print(f"Processed dir: {PROCESSED_DIR.resolve()}")

    all_images, class_names = collect_image_paths()
    prepare_output_dirs(class_names)

    splits = split_dataset(all_images)

    for split_name, items in splits.items():
        print(f"[INFO] Processing split: {split_name}, images: {len(items)}")
        for src_path, cls in items:
            filename = src_path.stem
            dst = PROCESSED_DIR / split_name / cls / f"{filename}.jpg"
            process_and_save_image(src_path, dst)

    print("Preprocessing completed successfully!")


if __name__ == "__main__":
    main()

