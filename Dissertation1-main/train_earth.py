import os
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import json

BASE_DIR = Path("data/earth/processed")

TRAIN_DIR = BASE_DIR / "train"
VAL_DIR = BASE_DIR / "val"
TEST_DIR = BASE_DIR / "test"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 15

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "earth_cnn.h5"
CLASS_INDEX_PATH = MODEL_DIR / "earth_class_indices.json"

SEED = 42


def build_cnn_model(input_shape, num_classes):
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(256, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def create_data_generators():
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        vertical_flip=False,
        fill_mode="nearest"
    )

    test_val_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

    train_gen = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=True,
        seed=SEED
    )

    val_gen = test_val_datagen.flow_from_directory(
        VAL_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False
    )

    test_gen = test_val_datagen.flow_from_directory(
        TEST_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False
    )

    return train_gen, val_gen, test_gen


def main():
    print("=== Training CNN on Earth Soil Dataset ===")
    print(f"Train dir: {TRAIN_DIR.resolve()}")
    print(f"Val dir:   {VAL_DIR.resolve()}")
    print(f"Test dir:  {TEST_DIR.resolve()}")

    train_gen, val_gen, test_gen = create_data_generators()

    num_classes = len(train_gen.class_indices)
    class_indices = train_gen.class_indices
    print(f"Classes (name -> index): {class_indices}")

    with open(CLASS_INDEX_PATH, "w") as f:
        json.dump(class_indices, f, indent=4)
    print(f"[INFO] Saved class indices to: {CLASS_INDEX_PATH}")

    input_shape = (*IMG_SIZE, 3)
    model = build_cnn_model(input_shape, num_classes)

    model.summary()

    checkpoint_path = MODEL_DIR / "earth_cnn_best.keras"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True
        )
    ]

    history = model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=val_gen,
        callbacks=callbacks
    )

    model.save(MODEL_PATH)
    print(f"[INFO] Saved final model to: {MODEL_PATH}")

    print("=== Evaluating on TEST set ===")
    test_gen.reset()
    test_loss, test_acc = model.evaluate(test_gen)
    print(f"Test Loss: {test_loss:.4f} | Test Accuracy: {test_acc:.4f}")

    print("=== Classification Report (TEST) ===")
    test_gen.reset()
    y_prob = model.predict(test_gen)
    y_pred = np.argmax(y_prob, axis=1)
    y_true = test_gen.classes

    target_names = list(test_gen.class_indices.keys())
    print(classification_report(y_true, y_pred, target_names=target_names))

    cm = confusion_matrix(y_true, y_pred)
    print("Confusion Matrix:")
    print(cm)

    print("=== Training complete. Baseline Earth CNN ready. ===")


if __name__ == "__main__":
    main()
