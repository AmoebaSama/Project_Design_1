"""
TensorFlow-based Mask R-CNN Training Script
Trains a Mask R-CNN model on the COCO-formatted soldering defect dataset
"""

import os
import json
import numpy as np
import tensorflow as tf
from pathlib import Path
import cv2
from PIL import Image
import matplotlib.pyplot as plt

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

class CocoDataset:
    """COCO dataset loader for TensorFlow"""

    def __init__(self, annotation_file, image_dir):
        with open(annotation_file, 'r') as f:
            self.coco_data = json.load(f)
        self.image_dir = Path(image_dir)
        self.image_info = {img['id']: img for img in self.coco_data['images']}
        self.annotations = self.coco_data['annotations']
        self.categories = {cat['id']: cat['name'] for cat in self.coco_data['categories']}

    def __len__(self):
        return len(self.image_info)

    def __getitem__(self, idx):
        img_id = list(self.image_info.keys())[idx]
        img_info = self.image_info[img_id]

        # Load image
        img_path = self.image_dir / img_info['file_name']
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Get annotations for this image
        img_annotations = [ann for ann in self.annotations if ann['image_id'] == img_id]

        # Create masks
        height, width = img_info['height'], img_info['width']
        masks = []
        class_ids = []

        for ann in img_annotations:
            if 'segmentation' in ann and ann['segmentation']:
                # For simplicity, create mask from bounding box (can be improved)
                mask = np.zeros((height, width), dtype=np.uint8)
                x, y, w, h = ann['bbox']
                mask[int(y):int(y+h), int(x):int(x+w)] = 1
                masks.append(mask)
                class_ids.append(ann['category_id'])

        if masks:
            masks = np.stack(masks, axis=-1)
        else:
            masks = np.zeros((height, width, 0), dtype=np.uint8)

        return image, masks, np.array(class_ids)

class MaskRCNNTrainer:
    """Simple Mask R-CNN trainer using TensorFlow"""

    def __init__(self, train_annotation_file, val_annotation_file, image_dir):
        self.train_dataset = CocoDataset(train_annotation_file, image_dir)
        self.val_dataset = CocoDataset(val_annotation_file, image_dir)
        self.num_classes = len(self.train_dataset.categories) + 1  # +1 for background

        print(f"Training dataset: {len(self.train_dataset)} images")
        print(f"Validation dataset: {len(self.val_dataset)} images")
        print(f"Number of classes: {self.num_classes}")

    def create_model(self):
        """Create a simple Mask R-CNN model"""
        base_model = tf.keras.applications.ResNet50(
            include_top=False,
            input_shape=(None, None, 3)
        )

        # Feature extraction
        inputs = tf.keras.Input(shape=(None, None, 3))
        features = base_model(inputs)

        # RPN (Region Proposal Network) - simplified
        rpn_conv = tf.keras.layers.Conv2D(256, (3, 3), padding='same')(features)
        rpn_class = tf.keras.layers.Conv2D(1, (1, 1))(rpn_conv)  # Objectness score
        rpn_bbox = tf.keras.layers.Conv2D(4, (1, 1))(rpn_conv)   # Bounding box regression

        # Detection head - simplified
        pooled_features = tf.keras.layers.GlobalAveragePooling2D()(features)
        class_logits = tf.keras.layers.Dense(self.num_classes)(pooled_features)
        bbox_pred = tf.keras.layers.Dense(self.num_classes * 4)(pooled_features)

        # Mask head
        mask_features = tf.keras.layers.Conv2DTranspose(256, (2, 2), strides=(2, 2))(features)
        masks = tf.keras.layers.Conv2D(self.num_classes, (1, 1), activation='sigmoid')(mask_features)

        model = tf.keras.Model(
            inputs=inputs,
            outputs=[rpn_class, rpn_bbox, class_logits, bbox_pred, masks]
        )

        return model

    def train(self, epochs=10, batch_size=2):
        """Train the model"""
        model = self.create_model()

        # Compile model
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
            loss={
                'rpn_class': 'binary_crossentropy',
                'rpn_bbox': 'mse',
                'class_logits': 'categorical_crossentropy',
                'bbox_pred': 'mse',
                'masks': 'binary_crossentropy'
            }
        )

        print("Starting training...")

        # Create data generators (simplified)
        train_gen = self.create_data_generator(self.train_dataset, batch_size)
        val_gen = self.create_data_generator(self.val_dataset, batch_size)

        # Train
        history = model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=epochs,
            steps_per_epoch=len(self.train_dataset) // batch_size,
            validation_steps=len(self.val_dataset) // batch_size
        )

        # Save model
        model.save('models/mask_rcnn_soldering.h5')
        print("Model saved to models/mask_rcnn_soldering.h5")

        return history

    def create_data_generator(self, dataset, batch_size):
        """Create data generator"""
        def generator():
            indices = np.arange(len(dataset))
            np.random.shuffle(indices)

            for i in range(0, len(indices), batch_size):
                batch_indices = indices[i:i+batch_size]
                batch_images = []
                batch_rpn_class = []
                batch_rpn_bbox = []
                batch_class_logits = []
                batch_bbox_pred = []
                batch_masks = []

                for idx in batch_indices:
                    image, masks, class_ids = dataset[idx]

                    # Resize image to fixed size for batching
                    image = tf.image.resize(image, (512, 512))

                    # Create dummy targets (simplified)
                    rpn_class = np.random.rand(512//16, 512//16, 1)  # RPN targets
                    rpn_bbox = np.random.rand(512//16, 512//16, 4)
                    class_logits = tf.one_hot(class_ids[:1], self.num_classes) if len(class_ids) > 0 else tf.one_hot([0], self.num_classes)
                    bbox_pred = np.random.rand(self.num_classes, 4)
                    mask = tf.image.resize(masks[:, :, :1] if masks.shape[-1] > 0 else np.zeros((512, 512, 1)), (512, 512))

                    batch_images.append(image)
                    batch_rpn_class.append(rpn_class)
                    batch_rpn_bbox.append(rpn_bbox)
                    batch_class_logits.append(class_logits)
                    batch_bbox_pred.append(bbox_pred)
                    batch_masks.append(mask)

                yield (
                    np.array(batch_images),
                    {
                        'rpn_class': np.array(batch_rpn_class),
                        'rpn_bbox': np.array(batch_rpn_bbox),
                        'class_logits': np.array(batch_class_logits),
                        'bbox_pred': np.array(batch_bbox_pred),
                        'masks': np.array(batch_masks)
                    }
                )

        return tf.data.Dataset.from_generator(
            generator,
            output_types=(
                tf.float32,
                {
                    'rpn_class': tf.float32,
                    'rpn_bbox': tf.float32,
                    'class_logits': tf.float32,
                    'bbox_pred': tf.float32,
                    'masks': tf.float32
                }
            ),
            output_shapes=(
                (None, 512, 512, 3),
                {
                    'rpn_class': (None, 32, 32, 1),
                    'rpn_bbox': (None, 32, 32, 4),
                    'class_logits': (None, self.num_classes),
                    'bbox_pred': (None, self.num_classes, 4),
                    'masks': (None, 512, 512, 1)
                }
            )
        )

def main():
    """Main training function"""
    print("Mask R-CNN Training for Soldering Defect Detection")
    print("=" * 50)

    # Check GPU
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"✓ GPU available: {gpus[0].name}")
    else:
        print("⚠ No GPU available, training will be slow")

    # Create trainer
    trainer = MaskRCNNTrainer(
        train_annotation_file='annotations/instances_train.json',
        val_annotation_file='annotations/instances_val.json',
        image_dir='.'
    )

    # Train model
    try:
        history = trainer.train(epochs=5, batch_size=1)
        print("Training completed successfully!")
    except Exception as e:
        print(f"Training failed: {e}")
        print("This is a simplified implementation. For production use, consider using:")
        print("- Detectron2 (if installation succeeds)")
        print("- TensorFlow Object Detection API")
        print("- Matterport Mask R-CNN implementation")

if __name__ == "__main__":
    main()