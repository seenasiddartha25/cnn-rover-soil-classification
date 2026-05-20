import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix

DATA_DIR = Path("data/earth/processed_soiltypes")
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR   = DATA_DIR / "val"
TEST_DIR  = DATA_DIR / "test"

IMG_SIZE = (224, 224)
BATCH = 32
SEED = 42

MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

OUT_MODEL  = MODELS_DIR / "earth_soiltypes_best.keras"
OUT_LABELS = MODELS_DIR / "earth_soiltypes_class_indices.json"

EPOCHS_STAGE1 = 10
EPOCHS_STAGE2 = 8

def build_model(num_classes):
    base = tf.keras.applications.MobileNetV2(
        include_top=False, weights="imagenet", input_shape=(224, 224, 3)
    )
    base.trainable = False

    inp = tf.keras.Input(shape=(224, 224, 3))
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inp)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    out = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inp, out)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model, base

def main():
    train_aug = ImageDataGenerator(
        rotation_range=12,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True
    )
    plain = ImageDataGenerator()

    train_gen = train_aug.flow_from_directory(
        TRAIN_DIR, target_size=IMG_SIZE, batch_size=BATCH,
        class_mode="categorical", shuffle=True, seed=SEED
    )
    val_gen = plain.flow_from_directory(
        VAL_DIR, target_size=IMG_SIZE, batch_size=BATCH,
        class_mode="categorical", shuffle=False
    )
    test_gen = plain.flow_from_directory(
        TEST_DIR, target_size=IMG_SIZE, batch_size=BATCH,
        class_mode="categorical", shuffle=False
    )

    num_classes = len(train_gen.class_indices)
    print("[INFO] Classes:", train_gen.class_indices)

    with open(OUT_LABELS, "w") as f:
        json.dump(train_gen.class_indices, f, indent=4)

    model, base = build_model(num_classes)

    ckpt = tf.keras.callbacks.ModelCheckpoint(
        filepath=str(OUT_MODEL), monitor="val_accuracy",
        save_best_only=True, verbose=1
    )
    es = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=4, restore_best_weights=True
    )

    print("\n=== Stage 1: Train classifier head ===")
    model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS_STAGE1, callbacks=[ckpt, es])

    print("\n=== Stage 2: Fine-tune last layers ===")
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS_STAGE2, callbacks=[ckpt, es])

    best = tf.keras.models.load_model(OUT_MODEL)

    print("\n=== TEST Evaluation (Earth soil types) ===")
    test_loss, test_acc = best.evaluate(test_gen)
    print(f"Test Loss: {test_loss:.4f} | Test Accuracy: {test_acc:.4f}")

    test_gen.reset()
    probs = best.predict(test_gen)
    y_pred = np.argmax(probs, axis=1)
    y_true = test_gen.classes
    names = list(test_gen.class_indices.keys())

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=names))
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

    print("\nSaved model:", OUT_MODEL)
    print(" Saved labels:", OUT_LABELS)

if __name__ == "__main__":
    main()
