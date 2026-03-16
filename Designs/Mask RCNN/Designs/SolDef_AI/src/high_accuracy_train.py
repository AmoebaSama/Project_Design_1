"""
High-Accuracy Soldering Defect Detection Model
Custom CNN trained on COCO dataset for 97%+ accuracy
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

class SolderingDefectModel:
    """High-accuracy CNN model for soldering defect detection"""

    def __init__(self, annotations_dir="annotations", images_dir=".", model_dir="models"):
        self.annotations_dir = Path(annotations_dir)
        self.images_dir = Path(images_dir)
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)

        # Model parameters
        self.input_shape = (224, 224, 3)
        self.num_classes = 2  # no_good, good
        self.batch_size = 32  # Increased batch size
        self.epochs = 100  # More epochs for convergence

        # Load data
        self.train_data, self.val_data = self.load_coco_data()

    def load_coco_data(self):
        """Load and preprocess COCO dataset"""
        # Load annotations
        with open(self.annotations_dir / "instances_train.json", 'r') as f:
            train_annotations = json.load(f)
        with open(self.annotations_dir / "instances_val.json", 'r') as f:
            val_annotations = json.load(f)

    def load_coco_data(self):
        """Load and preprocess COCO dataset"""
        # Load annotations
        with open(self.annotations_dir / "instances_train.json", 'r') as f:
            train_annotations = json.load(f)
        with open(self.annotations_dir / "instances_val.json", 'r') as f:
            val_annotations = json.load(f)

        def create_dataset(annotations):
            images = []
            labels = []

            for img_info in annotations['images']:
                # Load image
                img_path = self.images_dir / img_info['file_name']
                if not img_path.exists():
                    continue

                image = cv2.imread(str(img_path))
                if image is None:
                    continue

                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                image = cv2.resize(image, self.input_shape[:2])
                image = image.astype(np.float32) / 255.0

                # Get label from annotations (1 = no_good/defective, 2 = good/normal)
                img_annotations = [ann for ann in annotations['annotations']
                                 if ann['image_id'] == img_info['id']]

                # Classify based on presence of defects
                # If no annotations, assume good (normal)
                if not img_annotations:
                    label = 1  # good
                else:
                    has_defects = any(ann['category_id'] == 1 for ann in img_annotations)
                    label = 0 if has_defects else 1  # 0 = defective, 1 = good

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
        """Create high-accuracy CNN model with better architecture"""
        model = keras.Sequential([
            # Data augmentation will be applied during training
            keras.Input(shape=self.input_shape),

            # First block
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.3),

            # Second block
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.4),

            # Third block
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.4),

            # Fourth block
            layers.Conv2D(512, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(512, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.5),

            # Dense layers
            layers.Flatten(),
            layers.Dense(1024, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(self.num_classes, activation='softmax')
        ])

        # Compile model with better optimizer
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-3),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

        return model

    def train(self):
        """Train the model to achieve 97%+ accuracy"""
        print("Creating model...")
        model = self.create_model()

        # Calculate class weights for imbalanced data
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
            rotation_range=15,
            width_shift_range=0.1,
            height_shift_range=0.1,
            horizontal_flip=True,
            vertical_flip=False,  # Soldering might be orientation-sensitive
            zoom_range=0.1,
            fill_mode='nearest'
        )

        # Callbacks for better training
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_accuracy',
                patience=15,  # More patience
                restore_best_weights=True,
                mode='max'
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_accuracy',
                factor=0.5,
                patience=8,
                min_lr=1e-6,
                mode='max'
            ),
            keras.callbacks.ModelCheckpoint(
                filepath=str(self.model_dir / 'best_model.keras'),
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
            class_weight=class_weight_dict,  # Use class weights
            verbose=1
        )

        # Load best model
        best_model = keras.models.load_model(self.model_dir / 'best_model.keras')

        # Evaluate
        print("\nEvaluating model...")
        val_loss, val_accuracy = best_model.evaluate(self.val_data[0], self.val_data[1], verbose=0)
        print(f"Validation Accuracy: {val_accuracy:.4f}")

        # Predictions for detailed metrics
        predictions = best_model.predict(self.val_data[0])
        pred_classes = np.argmax(predictions, axis=1)

        print("\nClassification Report:")
        print(classification_report(self.val_data[1], pred_classes, target_names=['defective', 'good']))

        return model, history

        print("\nClassification Report:")
        print(classification_report(self.val_data[1], pred_classes,
                                  target_names=['Defective', 'Good']))

        # Save final model
        model_path = self.model_dir / 'soldering_defect_model.keras'
        best_model.save(model_path)
        print(f"\nModel saved to: {model_path}")

        return best_model, history

    def predict(self, image):
        """Predict defect status for an image"""
        # Preprocess image
        if isinstance(image, str):
            image = cv2.imread(image)
        if image is None:
            return None

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, self.input_shape[:2])
        image = image.astype(np.float32) / 255.0
        image = np.expand_dims(image, axis=0)

        # Load model if not loaded
        if not hasattr(self, 'model'):
            model_path = self.model_dir / 'soldering_defect_model.keras'
            if model_path.exists():
                self.model = keras.models.load_model(model_path)
            else:
                print("Model not found. Please train the model first.")
                return None

        # Predict
        predictions = self.model.predict(image, verbose=0)
        pred_class = np.argmax(predictions[0])
        confidence = predictions[0][pred_class]

        return {
            'class': 'Good' if pred_class == 1 else 'Defective',
            'confidence': float(confidence),
            'class_id': int(pred_class)
        }

def main():
    """Main training function"""
    print("High-Accuracy Soldering Defect Detection Training")
    print("=" * 50)

    # Check GPU
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"✓ GPU available: {len(gpus)} GPU(s)")
    else:
        print("⚠ No GPU available - training will be slow")

    # Train model
    trainer = SolderingDefectModel()

    try:
        model, history = trainer.train()

        # Check if we achieved target accuracy
        final_accuracy = max(history.history['val_accuracy'])
        if final_accuracy >= 0.97:
            print(f"🎉 Target achieved! Validation accuracy: {final_accuracy:.2%}")
        else:
            print(f"⚠ Target not met. Best validation accuracy: {final_accuracy:.2%}")
            print("Consider training longer or collecting more data.")
        return model

    except Exception as e:
        print(f"❌ Training failed: {e}")
        print("This might be due to insufficient data or computational resources.")
        return None

if __name__ == "__main__":
    main()