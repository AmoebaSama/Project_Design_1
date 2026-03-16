"""
Efficient Soldering Defect Detection Model
Uses transfer learning with MobileNetV2 for fast training on CPU
Targets 97%+ accuracy with optimized architecture
"""

import os
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import cv2
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

class EfficientSolderingModel:
    """Efficient CNN model using transfer learning for high accuracy"""

    def __init__(self, annotations_dir="annotations", images_dir=".", model_dir="models"):
        self.annotations_dir = Path(annotations_dir)
        self.images_dir = Path(images_dir)
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)

        # Model parameters optimized for speed and accuracy
        self.input_shape = (224, 224, 3)
        self.num_classes = 2
        self.batch_size = 16  # Smaller batch for CPU
        self.epochs = 50

        # Load data
        self.train_data, self.val_data = self.load_coco_data()

    def load_coco_data(self):
        """Load and preprocess COCO dataset"""
        with open(self.annotations_dir / "instances_train.json", 'r') as f:
            train_annotations = json.load(f)
        with open(self.annotations_dir / "instances_val.json", 'r') as f:
            val_annotations = json.load(f)

        def create_dataset(annotations):
            images = []
            labels = []

            for img_info in annotations['images']:
                img_path = self.images_dir / img_info['file_name']
                if not img_path.exists():
                    continue

                image = cv2.imread(str(img_path))
                if image is None:
                    continue

                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                image = cv2.resize(image, self.input_shape[:2])
                image = image.astype(np.float32) / 255.0

                # Get label from annotations
                img_annotations = [ann for ann in annotations['annotations']
                                 if ann['image_id'] == img_info['id']]

                if not img_annotations:
                    label = 1  # good (no defects)
                else:
                    has_defects = any(ann['category_id'] == 1 for ann in img_annotations)
                    label = 0 if has_defects else 1

                images.append(image)
                labels.append(label)

            return np.array(images), np.array(labels)

        print("Loading training data...")
        train_images, train_labels = create_dataset(train_annotations)
        print("Loading validation data...")
        val_images, val_labels = create_dataset(val_annotations)

        print(f"Training: {len(train_images)} images")
        print(f"Validation: {len(val_images)} images")

        return (train_images, train_labels), (val_images, val_labels)

    def create_model(self):
        """Create efficient model using MobileNetV2 transfer learning"""
        # Load pre-trained MobileNetV2
        base_model = keras.applications.MobileNetV2(
            input_shape=self.input_shape,
            include_top=False,
            weights='imagenet'
        )

        # Freeze base model layers
        base_model.trainable = False

        # Create model
        model = keras.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(self.num_classes, activation='softmax')
        ])

        # Compile with optimized settings
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-3),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

        return model

    def train(self):
        """Train the model efficiently"""
        print("Creating model...")
        model = self.create_model()

        # Calculate class weights
        from sklearn.utils.class_weight import compute_class_weight
        class_weights = compute_class_weight(
            'balanced',
            classes=np.unique(self.train_data[1]),
            y=self.train_data[1]
        )
        class_weight_dict = dict(enumerate(class_weights))
        print(f"Class weights: {class_weight_dict}")

        # Data augmentation
        datagen = keras.preprocessing.image.ImageDataGenerator(
            rotation_range=10,
            width_shift_range=0.1,
            height_shift_range=0.1,
            horizontal_flip=True,
            zoom_range=0.1,
            fill_mode='nearest'
        )

        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_accuracy',
                patience=10,
                restore_best_weights=True,
                mode='max'
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_accuracy',
                factor=0.5,
                patience=5,
                min_lr=1e-6,
                mode='max'
            ),
            keras.callbacks.ModelCheckpoint(
                filepath=str(self.model_dir / 'efficient_model.keras'),
                monitor='val_accuracy',
                save_best_only=True,
                mode='max'
            )
        ]

        print("Starting training...")
        history = model.fit(
            datagen.flow(self.train_data[0], self.train_data[1], batch_size=self.batch_size),
            validation_data=(self.val_data[0], self.val_data[1]),
            epochs=self.epochs,
            callbacks=callbacks,
            class_weight=class_weight_dict,
            verbose=1
        )

        # Fine-tune: unfreeze some layers
        print("\nFine-tuning model...")
        base_model = model.layers[0]
        base_model.trainable = True

        # Freeze all layers except the last 20
        for layer in base_model.layers[:-20]:
            layer.trainable = False

        # Recompile with lower learning rate
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-4),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

        # Continue training
        history_fine = model.fit(
            datagen.flow(self.train_data[0], self.train_data[1], batch_size=self.batch_size),
            validation_data=(self.val_data[0], self.val_data[1]),
            epochs=20,
            callbacks=callbacks,
            class_weight=class_weight_dict,
            verbose=1
        )

        # Load best model
        best_model = keras.models.load_model(self.model_dir / 'efficient_model.keras')

        # Evaluate
        print("\nEvaluating model...")
        val_loss, val_accuracy = best_model.evaluate(self.val_data[0], self.val_data[1], verbose=0)
        print(f"Validation Accuracy: {val_accuracy:.4f}")

        if val_accuracy >= 0.97:
            print("🎉 SUCCESS: Achieved 97%+ accuracy!")
        else:
            print(f"⚠️  Current accuracy: {val_accuracy:.1%} - needs improvement")

        # Predictions for detailed metrics
        predictions = best_model.predict(self.val_data[0])
        pred_classes = np.argmax(predictions, axis=1)

        print("\nClassification Report:")
        print(classification_report(self.val_data[1], pred_classes, target_names=['defective', 'good']))

        return model, history

def main():
    print("Efficient Soldering Defect Detection Training")
    print("=" * 50)

    trainer = EfficientSolderingModel()
    model, history = trainer.train()

    print("\nTraining completed!")
    print("Model saved to: models/efficient_model.keras")

if __name__ == "__main__":
    main()