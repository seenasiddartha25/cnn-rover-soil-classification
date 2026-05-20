import json
from pathlib import Path
import numpy as np
import tensorflow as tf
import streamlit as st
from PIL import Image

EARTH_MODEL = Path("models/earth_soiltypes_best.keras")
EARTH_LABELS = Path("models/earth_soiltypes_class_indices.json")

MARS_MODEL = Path("models/mars_transfer_best.keras")
MARS_LABELS = Path("models/mars_class_indices.json")
MARS_ALIAS = Path("models/mars_label_alias.json")

IMG_SIZE = (224, 224)

@st.cache_resource
def load_model(path: Path):
    return tf.keras.models.load_model(path)

def idx_to_class(labels_path: Path):
    class_to_idx = json.load(open(labels_path, "r"))
    return {v: k for k, v in class_to_idx.items()}

def preprocess(pil_img: Image.Image):
    img = pil_img.convert("RGB").resize(IMG_SIZE)
    arr = np.array(img).astype("float32") / 255.0
    return np.expand_dims(arr, axis=0)

def topk(probs, k=5):
    idx = np.argsort(probs)[::-1][:k]
    return [(int(i), float(probs[i])) for i in idx]

st.set_page_config(page_title="Soil Classification Rover Demo", layout="centered")
st.title(" Soil Classification Rover Demo (Earth + Mars)")

mode = st.radio("Select Mode", ["Earth Soil Types", "Mars Terrain (AI4Mars)"], horizontal=True)
uploaded = st.file_uploader("Upload an image (jpg/png)", type=["jpg","jpeg","png"])

if uploaded:
    pil = Image.open(uploaded)
    st.image(pil, caption="Input Image", use_container_width=True)

    if mode == "Earth Soil Types":
        if not (EARTH_MODEL.exists() and EARTH_LABELS.exists()):
            st.error("Earth model/labels missing. Train Earth model first.")
            st.stop()

        model = load_model(EARTH_MODEL)
        labels = idx_to_class(EARTH_LABELS)

        x = preprocess(pil)
        probs = model.predict(x)[0]
        st.subheader("Top Predictions (Earth)")
        for rank, (i, p) in enumerate(topk(probs, 5), start=1):
            st.write(f"**{rank}. {labels[i]}** — confidence: `{p:.4f}`")

    else:
        if not (MARS_MODEL.exists() and MARS_LABELS.exists()):
            st.error("Mars model/labels missing. Train Mars model first.")
            st.stop()

        model = load_model(MARS_MODEL)
        labels = idx_to_class(MARS_LABELS)
        alias = json.load(open(MARS_ALIAS, "r")) if MARS_ALIAS.exists() else {}

        x = preprocess(pil)
        probs = model.predict(x)[0]
        st.subheader("Top Predictions (Mars)")
        for rank, (i, p) in enumerate(topk(probs, 5), start=1):
            raw = labels[i]
            nice = alias.get(raw, raw)
            st.write(f"**{rank}. {nice}** (raw: `{raw}`) — confidence: `{p:.4f}`")
