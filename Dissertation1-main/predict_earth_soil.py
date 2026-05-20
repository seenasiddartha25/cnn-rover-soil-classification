import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from PIL import Image

MODEL_PATH = Path("models/earth_soiltypes_best.keras")
LABELS_PATH = Path("models/earth_soiltypes_class_indices.json")

IMG_SIZE = (224, 224)

def load_idx_to_class():
    class_to_idx = json.load(open(LABELS_PATH, "r"))
    return {v: k for k, v in class_to_idx.items()}

def preprocess(image_path: Path):
    img = Image.open(image_path).convert("RGB").resize(IMG_SIZE)
    arr = np.array(img).astype("float32") / 255.0
    return np.expand_dims(arr, axis=0)

def main():
    model = tf.keras.models.load_model(MODEL_PATH)
    idx_to_class = load_idx_to_class()

    img_path = Path("data/earth/sample_earth.jpg")
    if not img_path.exists():
        raise FileNotFoundError("Put a test image at data/earth/sample_earth.jpg")

    x = preprocess(img_path)
    probs = model.predict(x)[0]
    top = np.argsort(probs)[::-1][:5]

    print("\n=== Earth Soil Type Prediction (Top 5) ===")
    for i in top:
        print(f"{idx_to_class[i]:<20} prob={probs[i]:.4f}")

if __name__ == "__main__":
    main()
