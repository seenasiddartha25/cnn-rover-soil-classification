import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

MODEL_PATH = Path("models/mars_transfer_best.keras")
CLASS_INDEX_PATH = Path("models/mars_class_indices.json")

IMG_SIZE = (224, 224)

def load_labels():
    with open(CLASS_INDEX_PATH, "r") as f:
        class_to_idx = json.load(f)
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    return idx_to_class

def preprocess_image(image_path: Path):
    img = Image.open(image_path).convert("RGB")
    img = img.resize(IMG_SIZE)
    arr = np.array(img).astype("float32") / 255.0
    arr = np.expand_dims(arr, axis=0)  
    return arr

def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    if not CLASS_INDEX_PATH.exists():
        raise FileNotFoundError(f"Class index not found: {CLASS_INDEX_PATH}")

    model = tf.keras.models.load_model(MODEL_PATH)
    idx_to_class = load_labels()

    test_image = Path("data/mars/raw/sample_mars.jpg")

    if not test_image.exists():
        raise FileNotFoundError(
            f"Put a Mars image at: {test_image}\n"
            f"Example: copy any Perseverance jpg into data/mars/raw/ and rename to sample_mars.jpg"
        )

    x = preprocess_image(test_image)
    probs = model.predict(x)[0]
    top = np.argsort(probs)[::-1][:5]

    print("\n=== Prediction (Top 5) ===")
    for i in top:
        print(f"{idx_to_class[i]:<20}  prob={probs[i]:.4f}")

if __name__ == "__main__":
    main()
