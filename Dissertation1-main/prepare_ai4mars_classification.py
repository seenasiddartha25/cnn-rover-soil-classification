import os
import random
import json
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

AI4MARS_ROOT = Path("data/mars/ai4mars/raw/ai4mars-dataset-merged-0.6")

OUT_ROOT = Path("data/mars/ai4mars/processed_classification")
PATCH_SIZE = 224
PATCHES_PER_IMAGE = 8    
MIN_DOMINANCE = 0.60     
SEED = 42

SPLITS = {"train": 0.7, "val": 0.15, "test": 0.15}

IMG_EXTS = {".jpg", ".jpeg", ".png"}
MASK_EXTS = {".png", ".jpg"}

MASK_HINTS = ["mask", "masks", "label", "labels", "gt", "truth", "seg", "segmentation"]


random.seed(SEED)
np.random.seed(SEED)


def is_image(p: Path) -> bool:
    return p.suffix.lower() in IMG_EXTS


def is_mask(p: Path) -> bool:
    return p.suffix.lower() in MASK_EXTS


def find_top_level_structure(root: Path):
    tops = [p for p in root.iterdir()]
    print("\n[INFO] Top-level items in AI4MARS root:")
    for p in tops:
        print(" -", p.name)


def discover_images_and_masks(root: Path):
    """
    Heuristic:
    - Images are usually in folders without 'mask/label/gt' in their path
    - Masks are in folders that contain those words
    Then we pair by filename stem.
    """
    all_files = list(root.rglob("*"))
    img_files = []
    mask_files = []

    for f in all_files:
        if not f.is_file():
            continue
        if not is_image(f) and not is_mask(f):
            continue

        low = str(f).lower()
        if any(h in low for h in MASK_HINTS):
            if is_mask(f):
                mask_files.append(f)
        else:
            if is_image(f):
                img_files.append(f)

    imgs_by_stem = defaultdict(list)
    masks_by_stem = defaultdict(list)

    for p in img_files:
        imgs_by_stem[p.stem].append(p)
    for p in mask_files:
        masks_by_stem[p.stem].append(p)

    pairs = []
    for stem, imgs in imgs_by_stem.items():
        if stem in masks_by_stem:
            pairs.append((imgs[0], masks_by_stem[stem][0]))

    print(f"\n[INFO] Found images (candidates): {len(img_files)}")
    print(f"[INFO] Found masks  (candidates): {len(mask_files)}")
    print(f"[INFO] Paired image+mask by stem: {len(pairs)}")

    if len(pairs) == 0:
        raise RuntimeError(
            "Could not pair images and masks automatically.\n"
            "Run:  dir /b data\\mars\\ai4mars\\raw\\ai4mars-dataset-merged-0.6\n"
            "and share the top-level folder names."
        )

    return pairs


def load_rgb(path: Path) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    return np.array(img)


def load_mask(path: Path) -> np.ndarray:
    """
    AI4Mars masks are typically single-channel class IDs or paletted PNG.
    We convert to numpy array; if RGB mask, we reduce to a single ID via hashing.
    """
    m = Image.open(path)
    arr = np.array(m)

    if arr.ndim == 2:
        return arr.astype(np.int32)

    # If RGB mask: map each unique color to an integer id
    if arr.ndim == 3 and arr.shape[2] >= 3:
        rgb = arr[:, :, :3].astype(np.int32)
        # hash colors into a single int
        return (rgb[:, :, 0] << 16) + (rgb[:, :, 1] << 8) + rgb[:, :, 2]

    raise ValueError(f"Unsupported mask format: {path}, shape={arr.shape}")


def infer_class_names_from_masks(pairs, max_scan=50):
    """
    Scan some masks to find unique IDs.
    If IDs are huge (RGB-hash), we'll still name them class_<id>.
    """
    ids = Counter()
    for i, (_, mpath) in enumerate(pairs[:max_scan]):
        m = load_mask(mpath)
        u, c = np.unique(m, return_counts=True)
        for ui, ci in zip(u.tolist(), c.tolist()):
            ids[ui] += ci

    most_common = [k for k, _ in ids.most_common(20)]
    print("\n[INFO] Most common mask IDs (sample scan):")
    print(most_common[:20])

    # Create readable names
    class_map = {}
    for k in ids.keys():
        class_map[int(k)] = f"class_{int(k)}"
    return class_map


def safe_mkdir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def write_patch(out_path: Path, patch_rgb: np.ndarray):
    Image.fromarray(patch_rgb).save(out_path, quality=95)


def majority_label(mask_patch: np.ndarray):
    vals, counts = np.unique(mask_patch, return_counts=True)
    idx = np.argmax(counts)
    return int(vals[idx]), float(counts[idx]) / float(mask_patch.size)


def split_items(items):
    random.shuffle(items)
    n = len(items)
    n_train = int(n * SPLITS["train"])
    n_val = int(n * SPLITS["val"])
    train = items[:n_train]
    val = items[n_train:n_train + n_val]
    test = items[n_train + n_val:]
    return {"train": train, "val": val, "test": test}


def main():
    print("=== Preparing AI4Mars -> Mars Classification Dataset (patch-based) ===")
    print(f"AI4MARS_ROOT: {AI4MARS_ROOT.resolve()}")
    print(f"OUT_ROOT:     {OUT_ROOT.resolve()}")

    if not AI4MARS_ROOT.exists():
        raise RuntimeError(f"AI4Mars root not found: {AI4MARS_ROOT}")

    find_top_level_structure(AI4MARS_ROOT)

    pairs = discover_images_and_masks(AI4MARS_ROOT)

    if OUT_ROOT.exists():
        import shutil
        shutil.rmtree(OUT_ROOT)

    split = split_items(pairs)

    class_map = infer_class_names_from_masks(pairs, max_scan=80)

    safe_mkdir(OUT_ROOT)
    with open(OUT_ROOT / "class_map.json", "w") as f:
        json.dump(class_map, f, indent=2)

    kept_counts = Counter()
    skipped = 0

    for split_name, split_pairs in split.items():
        print(f"\n[INFO] Processing split: {split_name} | images: {len(split_pairs)}")

        for img_path, mask_path in split_pairs:
            try:
                img = load_rgb(img_path)
                mask = load_mask(mask_path)

                if img.shape[:2] != mask.shape[:2]:
                    mask_img = Image.fromarray(mask.astype(np.uint8))
                    mask_img = mask_img.resize((img.shape[1], img.shape[0]), resample=Image.NEAREST)
                    mask = np.array(mask_img).astype(np.int32)

                H, W = img.shape[:2]
                if H < PATCH_SIZE or W < PATCH_SIZE:
                    skipped += 1
                    continue

                for k in range(PATCHES_PER_IMAGE):
                    y = random.randint(0, H - PATCH_SIZE)
                    x = random.randint(0, W - PATCH_SIZE)

                    img_patch = img[y:y+PATCH_SIZE, x:x+PATCH_SIZE]
                    mask_patch = mask[y:y+PATCH_SIZE, x:x+PATCH_SIZE]

                    lab, dom = majority_label(mask_patch)

                    if dom < MIN_DOMINANCE:
                        skipped += 1
                        continue

                    cls_name = class_map.get(lab, f"class_{lab}")
                    out_dir = OUT_ROOT / split_name / cls_name
                    safe_mkdir(out_dir)

                    out_name = f"{img_path.stem}_x{x}_y{y}_p{k}.jpg"
                    out_path = out_dir / out_name
                    write_patch(out_path, img_patch)

                    kept_counts[(split_name, cls_name)] += 1

            except Exception:
                skipped += 1
                continue

    print("\n=== DONE ===")
    print("[INFO] Patch counts per split/class (top 20):")
    for (sp, cls), cnt in kept_counts.most_common(20):
        print(f" - {sp}/{cls}: {cnt}")

    print(f"[INFO] Skipped patches/images due to dominance/size/errors: {skipped}")
    print(f"[INFO] Output dataset created at: {OUT_ROOT.resolve()}")
    print("\nNext: we will train a Mars classifier + transfer learning from Earth model.")


if __name__ == "__main__":
    main()
