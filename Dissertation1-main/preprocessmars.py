import os
from pathlib import Path
import cv2

RAW_DIR = Path("data/mars/raw")
PROCESSED_DIR = Path("data/mars/processed")

IMG_SIZE = (224, 224)
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in VALID_EXTENSIONS


def find_labeled_mode():
    subdirs = [d for d in RAW_DIR.iterdir() if d.is_dir()]
    labeled_dirs = [d for d in subdirs if any(is_image_file(p) for p in d.glob("*"))]

    if labeled_dirs:
        print("[INFO] Detected LABELED Mars dataset structure.")
        return "labeled", labeled_dirs
    else:
        print("[INFO] Detected UNLABELED Mars dataset structure.")
        return "unlabeled", []


def process_unlabeled():
    out_dir = PROCESSED_DIR / "unlabeled"
    out_dir.mkdir(parents=True, exist_ok=True)

    image_paths = [p for p in RAW_DIR.glob("**/*") if p.is_file() and is_image_file(p)]
    print(f"[UNLABELED] Found {len(image_paths)} images.")

    for img_path in image_paths:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_AREA)
        dst_path = out_dir / (img_path.stem + ".jpg")
        cv2.imwrite(str(dst_path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    print(f"[UNLABELED] Output: {out_dir}")


def process_labeled(class_dirs):
    for class_dir in class_dirs:
        out_dir = PROCESSED_DIR / "all" / class_dir.name
        out_dir.mkdir(parents=True, exist_ok=True)

        image_paths = [p for p in class_dir.glob("**/*") if p.is_file() and is_image_file(p)]
        print(f"[LABELED] {class_dir.name}: {len(image_paths)} images")

        for img_path in image_paths:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_AREA)
            dst_path = out_dir / (img_path.stem + ".jpg")
            cv2.imwrite(str(dst_path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    print(f"[LABELED] Output: {PROCESSED_DIR / 'all'}")


def main():
    if not RAW_DIR.exists():
        raise RuntimeError(f"Raw directory not found: {RAW_DIR}")

    mode, class_dirs = find_labeled_mode()
    if mode == "unlabeled":
        process_unlabeled()
    else:
        process_labeled(class_dirs)

    print("=== Done ===")


if __name__ == "__main__":
    main()
