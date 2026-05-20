import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix


MARS_ROOT = Path("data/mars/ai4mars/processed_classification")
TRAIN_DIR = MARS_ROOT / "train"
VAL_DIR   = MARS_ROOT / "val"
TEST_DIR  = MARS_ROOT / "test"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

EARTH_MODEL_CANDIDATES = [
    MODELS_DIR / "earth_cnn_best.keras",
    MODELS_DIR / "earth_cnn.h5",
]

OUT_MODEL_PATH = MODELS_DIR / "mars_transfer_best.keras"
OUT_LABELS_PATH = MODELS_DIR / "mars_class_indices.json"

EPOCHS_STAGE1 = 8      
EPOCHS_STAGE2 = 8     

LR_STAGE1 = 1e-4
LR_STAGE2 = 1e-5

UNFREEZE_LAST_N_LAYERS = 6


def load_earth_model():
    for p in EARTH_MODEL_CANDIDATES:
        if p.exists():
            print(f"[INFO] Loading Earth model: {p}")
            return tf.keras.models.load_model(p)
    raise FileNotFoundError(
        "Could not find Earth model. Expected one of:\n" +
        "\n".join(str(x) for x in EARTH_MODEL_CANDIDATES)
    )


def make_generators():
    train_aug = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        fill_mode="nearest"
    )
    plain = ImageDataGenerator(rescale=1.0 / 255.0)

    train_gen = train_aug.flow_from_directory(
        TRAIN_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=True,
        seed=SEED
    )

    val_gen = plain.flow_from_directory(
        VAL_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False
    )

    test_gen = plain.flow_from_directory(
        TEST_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False
    )

    return train_gen, val_gen, test_gen


def build_mars_model_from_earth(earth_model, num_mars_classes):
    """
    Robust transfer-learning builder.
    Fixes 'Sequential has never been called' error.
    """

    dummy = tf.zeros((1, IMG_SIZE[0], IMG_SIZE[1], 3))
    _ = earth_model(dummy, training=False)

    feature_extractor = models.Model(
        inputs=earth_model.inputs,
        outputs=earth_model.layers[-2].output,
        name="earth_feature_extractor"
    )

    inputs = layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    x = feature_extractor(inputs, training=False)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(num_mars_classes, activation="softmax")(x)

    return models.Model(inputs, outputs, name="earth_to_mars_transfer")


def freeze_all_but_head(model):
    for layer in model.layers[:-3]:
        layer.trainable = False
    for layer in model.layers[-3:]:
        layer.trainable = True


def unfreeze_last_n_layers(model, n=6):
    for layer in model.layers:
        layer.trainable = False
    for layer in model.layers[-n:]:
        layer.trainable = True


def evaluate_and_report(model, test_gen):
    test_gen.reset()
    y_prob = model.predict(test_gen, verbose=1)
    y_pred = np.argmax(y_prob, axis=1)
    y_true = test_gen.classes

    labels = list(test_gen.class_indices.keys())

    print("\n=== Classification Report (Mars TEST) ===")
    print(classification_report(y_true, y_pred, target_names=labels))

    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))


def main():
    print("=== Transfer Learning: Earth CNN → Mars AI4Mars ===")

    train_gen, val_gen, test_gen = make_generators()
    num_classes = len(train_gen.class_indices)

    print(f"[INFO] Mars classes: {num_classes}")
    print(f"[INFO] class_indices: {train_gen.class_indices}")

    with open(OUT_LABELS_PATH, "w") as f:
        json.dump(train_gen.class_indices, f, indent=4)

    print(f"[INFO] Saved Mars class indices → {OUT_LABELS_PATH}")

    earth_model = load_earth_model()
    mars_model = build_mars_model_from_earth(earth_model, num_classes)

    print("\n=== Stage 1: Training classifier head ===")
    freeze_all_but_head(mars_model)

    mars_model.compile(
        optimizer=tf.keras.optimizers.Adam(LR_STAGE1),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    ckpt = tf.keras.callbacks.ModelCheckpoint(
        filepath=str(OUT_MODEL_PATH),
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    )

    es = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True
    )

    mars_model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS_STAGE1,
        callbacks=[ckpt, es]
    )

    print("\n=== Stage 2: Fine-tuning last layers ===")
    unfreeze_last_n_layers(mars_model, UNFREEZE_LAST_N_LAYERS)

    mars_model.compile(
        optimizer=tf.keras.optimizers.Adam(LR_STAGE2),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    mars_model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS_STAGE2,
        callbacks=[ckpt, es]
    )

    print(f"\n[INFO] Loading best model → {OUT_MODEL_PATH}")
    best_model = tf.keras.models.load_model(OUT_MODEL_PATH)

    print("\n=== Final Evaluation on Mars TEST set ===")
    test_loss, test_acc = best_model.evaluate(test_gen, verbose=1)
    print(f"Mars Test Loss: {test_loss:.4f}")
    print(f"Mars Test Accuracy: {test_acc:.4f}")

    evaluate_and_report(best_model, test_gen)

    print("\n DONE: Mars transfer model trained successfully")


if __name__ == "__main__":
    main()