"""
TensorFlow Object Detection Training for Soldering Defects
Uses TensorFlow Object Detection API with SSD MobileNet for high accuracy
"""

import os
import json
import tensorflow as tf
from object_detection.utils import dataset_util
from object_detection.utils import label_map_util
from object_detection.utils import config_util
from object_detection.builders import model_builder
from object_detection.utils import visualization_utils as viz_utils
import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

class SolderingDefectTrainer:
    """TensorFlow Object Detection trainer for soldering defects"""

    def __init__(self, annotations_dir, images_dir, output_dir):
        self.annotations_dir = Path(annotations_dir)
        self.images_dir = Path(images_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Load COCO annotations
        with open(self.annotations_dir / "instances_train.json", 'r') as f:
            self.train_data = json.load(f)
        with open(self.annotations_dir / "instances_val.json", 'r') as f:
            self.val_data = json.load(f)

        # Create label map
        self.label_map = {
            1: 'no_good',
            2: 'good'
        }
        self.create_label_map()

        print(f"Training dataset: {len(self.train_data['images'])} images")
        print(f"Validation dataset: {len(self.val_data['images'])} images")

    def create_label_map(self):
        """Create label map file for TensorFlow Object Detection"""
        label_map_path = self.output_dir / "label_map.pbtxt"
        with open(label_map_path, 'w') as f:
            for id, name in self.label_map.items():
                f.write(f"item {{\n")
                f.write(f"  id: {id}\n")
                f.write(f"  name: '{name}'\n")
                f.write("}\n\n")
        print(f"Label map created: {label_map_path}")

    def create_tf_record(self, coco_data, output_path):
        """Convert COCO format to TFRecord"""
        writer = tf.io.TFRecordWriter(str(output_path))

        for image_info in coco_data['images']:
            # Find corresponding annotations
            image_annotations = [ann for ann in coco_data['annotations']
                               if ann['image_id'] == image_info['id']]

            if not image_annotations:
                continue

            # Load image
            image_path = self.images_dir / image_info['file_name']
            if not image_path.exists():
                print(f"Warning: Image not found: {image_path}")
                continue

            with tf.io.gfile.GFile(str(image_path), 'rb') as fid:
                encoded_image = fid.read()

            image = cv2.imread(str(image_path))
            if image is None:
                continue

            height, width = image.shape[:2]

            # Extract bounding boxes and classes
            xmins, xmaxs, ymins, ymaxs = [], [], [], []
            classes_text = []
            classes = []

            for ann in image_annotations:
                if 'bbox' in ann:
                    x, y, w, h = ann['bbox']
                    xmins.append(x / width)
                    xmaxs.append((x + w) / width)
                    ymins.append(y / height)
                    ymaxs.append((y + h) / height)
                    classes.append(ann['category_id'])
                    classes_text.append(self.label_map[ann['category_id']].encode('utf8'))

            # Create TF Example
            tf_example = tf.train.Example(features=tf.train.Features(feature={
                'image/height': dataset_util.int64_feature(height),
                'image/width': dataset_util.int64_feature(width),
                'image/filename': dataset_util.bytes_feature(image_info['file_name'].encode('utf8')),
                'image/source_id': dataset_util.bytes_feature(str(image_info['id']).encode('utf8')),
                'image/encoded': dataset_util.bytes_feature(encoded_image),
                'image/format': dataset_util.bytes_feature(b'jpg'),
                'image/object/bbox/xmin': dataset_util.float_list_feature(xmins),
                'image/object/bbox/xmax': dataset_util.float_list_feature(xmaxs),
                'image/object/bbox/ymin': dataset_util.float_list_feature(ymins),
                'image/object/bbox/ymax': dataset_util.float_list_feature(ymaxs),
                'image/object/class/text': dataset_util.bytes_list_feature(classes_text),
                'image/object/class/label': dataset_util.int64_list_feature(classes),
            }))

            writer.write(tf_example.SerializeToString())

        writer.close()
        print(f"TFRecord created: {output_path}")

    def create_tf_records(self):
        """Create training and validation TFRecords"""
        train_record = self.output_dir / "train.record"
        val_record = self.output_dir / "val.record"

        print("Creating training TFRecord...")
        self.create_tf_record(self.train_data, train_record)

        print("Creating validation TFRecord...")
        self.create_tf_record(self.val_data, val_record)

        return train_record, val_record

    def create_config(self, train_record, val_record, label_map_path, num_steps=20000):
        """Create model configuration"""
        config_path = self.output_dir / "pipeline.config"

        # Use SSD MobileNet V2 for fast training and high accuracy
        config_text = f"""
model {{
  ssd {{
    num_classes: {len(self.label_map)}
    image_resizer {{
      fixed_shape_resizer {{
        height: 300
        width: 300
      }}
    }}
    feature_extractor {{
      type: "ssd_mobilenet_v2_fpn_keras"
      depth_multiplier: 1.0
      min_depth: 16
      conv_hyperparams {{
        regularizer {{
          l2_regularizer {{
            weight: 3.9999998989515007e-05
          }}
        }}
        initializer {{
          random_normal_initializer {{
            mean: 0.0
            stddev: 0.009999999776482582
          }}
        }}
        activation: RELU_6
        batch_norm {{
          decay: 0.996999979019165
          scale: true
          epsilon: 0.0010000000474974513
        }}
      }}
      override_base_feature_extractor_hyperparams: true
    }}
    box_coder {{
      faster_rcnn_box_coder {{
        y_scale: 10.0
        x_scale: 10.0
        height_scale: 5.0
        width_scale: 5.0
      }}
    }}
    matcher {{
      argmax_matcher {{
        matched_threshold: 0.5
        unmatched_threshold: 0.5
        ignore_thresholds: false
        negatives_lower_than_unmatched: true
        force_match_for_each_row: true
        use_matmul_gather: true
      }}
    }}
    similarity_calculator {{
      iou_similarity {{
      }}
    }}
    box_predictor {{
      weight_shared_convolutional_box_predictor {{
        conv_hyperparams {{
          regularizer {{
            l2_regularizer {{
              weight: 3.9999998989515007e-05
            }}
          }}
          initializer {{
            random_normal_initializer {{
              mean: 0.0
              stddev: 0.009999999776482582
            }}
          }}
          activation: RELU_6
          batch_norm {{
            decay: 0.996999979019165
            scale: true
            epsilon: 0.0010000000474974513
          }}
        }}
        depth: 128
        num_layers_before_predictor: 4
        kernel_size: 3
        class_prediction_bias_init: -4.599999904632568
        use_dropout: true
        dropout_keep_probability: 0.8
      }}
    }}
    anchor_generator {{
      multiscale_anchor_generator {{
        min_level: 3
        max_level: 7
        anchor_scale: 4.0
        aspect_ratios: [1.0, 2.0, 0.5]
        scales_per_octave: 2
      }}
    }}
    post_processing {{
      batch_non_max_suppression {{
        score_threshold: 1e-8
        iou_threshold: 0.6
        max_detections_per_class: 100
        max_total_detections: 100
      }}
      score_converter: SIGMOID
    }}
    normalize_loss_by_num_matches: true
    loss {{
      localization_loss {{
        weighted_smooth_l1 {{
        }}
      }}
      classification_loss {{
        weighted_sigmoid_focal {{
          gamma: 2.0
          alpha: 0.25
        }}
      }}
      classification_weight: 1.0
      localization_weight: 1.0
    }}
    encode_background_as_zeros: true
    normalize_loc_loss_by_codesize: true
    inplace_batchnorm_update: true
    freeze_batchnorm: false
  }}
}}

train_config {{
  batch_size: 8
  data_augmentation_options {{
    random_horizontal_flip {{
    }}
  }}
  data_augmentation_options {{
    random_crop_image {{
      min_object_covered: 0.0
      min_aspect_ratio: 0.75
      max_aspect_ratio: 3.0
      min_area: 0.75
      max_area: 1.0
      overlap_thresh: 0.0
    }}
  }}
  sync_replicas: true
  optimizer {{
    momentum_optimizer {{
      learning_rate {{
        cosine_decay_learning_rate {{
          learning_rate_base: 0.07999999821186066
          total_steps: {num_steps}
          warmup_learning_rate: 0.026666000485420227
          warmup_steps: 1000
        }}
      }}
      momentum_optimizer_value: 0.8999999761581421
    }}
    use_moving_average: false
  }}
  fine_tune_checkpoint: "http://download.tensorflow.org/models/object_detection/tf2/20200711/ssd_mobilenet_v2_fpnlite_320x320_coco17_tpu-8.tar.gz"
  num_steps: {num_steps}
  startup_delay_steps: 0.0
  replicas_to_aggregate: 8
  max_number_of_boxes: 100
  unpad_groundtruth_tensors: false
  fine_tune_checkpoint_type: "detection"
  use_bfloat16: false
  fine_tune_checkpoint_version: V2
}}

train_input_reader {{
  label_map_path: "{label_map_path}"
  tf_record_input_reader {{
    input_path: "{train_record}"
  }}
}}

eval_config {{
  metrics_set: "coco_detection_metrics"
  use_moving_averages: false
}}

eval_input_reader {{
  label_map_path: "{label_map_path}"
  shuffle: false
  num_epochs: 1
  tf_record_input_reader {{
    input_path: "{val_record}"
  }}
}}
"""

        with open(config_path, 'w') as f:
            f.write(config_text)

        print(f"Config created: {config_path}")
        return config_path

    def train(self, num_steps=20000):
        """Train the model"""
        print("Setting up training...")

        # Create TFRecords
        train_record, val_record = self.create_tf_records()

        # Create label map path
        label_map_path = self.output_dir / "label_map.pbtxt"

        # Create config
        config_path = self.create_config(train_record, val_record, label_map_path, num_steps)

        print("Starting training...")

        # Build and train model
        pipeline_config = config_util.get_configs_from_pipeline_file(str(config_path))
        model_config = pipeline_config['model']
        train_config = pipeline_config['train_config']
        train_input_config = pipeline_config['train_input_config']

        # Build detection model
        detection_model = model_builder.build(model_config=model_config, is_training=True)

        # Setup training
        strategy = tf.distribute.MirroredStrategy()
        with strategy.scope():
            model = model_builder.build(model_config=model_config, is_training=True)

            # Load checkpoint if available
            if train_config.fine_tune_checkpoint:
                ckpt = tf.train.Checkpoint(model=model)
                ckpt.restore(train_config.fine_tune_checkpoint).expect_partial()

            # Compile model
            model.compile(
                optimizer=tf.keras.optimizers.SGD(
                    learning_rate=train_config.optimizer.momentum_optimizer.learning_rate.cosine_decay_learning_rate.learning_rate_base,
                    momentum=train_config.optimizer.momentum_optimizer.momentum_optimizer_value
                ),
                loss={'loss': lambda y_true, y_pred: y_pred}  # Custom loss handled by model
            )

        # Create dataset
        train_dataset = self.create_dataset(train_record, label_map_path, is_training=True)

        # Train
        model.fit(
            train_dataset,
            epochs=1,
            steps_per_epoch=num_steps,
            callbacks=[
                tf.keras.callbacks.ModelCheckpoint(
                    filepath=str(self.output_dir / "model_{epoch:02d}"),
                    save_weights_only=True,
                    save_freq=5000
                ),
                tf.keras.callbacks.TensorBoard(log_dir=str(self.output_dir / "logs"))
            ]
        )

        # Save final model
        model.save(str(self.output_dir / "soldering_defect_model"))
        print(f"Model saved to: {self.output_dir / 'soldering_defect_model'}")

        return model

    def create_dataset(self, tfrecord_path, label_map_path, is_training=True):
        """Create TensorFlow dataset from TFRecord"""
        # This is a simplified version - in practice you'd use the full TF OD API
        def parse_tfrecord_fn(example):
            feature_description = {
                'image/encoded': tf.io.FixedLenFeature([], tf.string),
                'image/object/bbox/xmin': tf.io.VarLenFeature(tf.float32),
                'image/object/bbox/xmax': tf.io.VarLenFeature(tf.float32),
                'image/object/bbox/ymin': tf.io.VarLenFeature(tf.float32),
                'image/object/bbox/ymax': tf.io.VarLenFeature(tf.float32),
                'image/object/class/label': tf.io.VarLenFeature(tf.int64),
            }

            example = tf.io.parse_single_example(example, feature_description)

            # Decode image
            image = tf.io.decode_jpeg(example['image/encoded'], channels=3)
            image = tf.image.resize(image, [300, 300])

            # Parse bounding boxes and classes
            bboxes = tf.stack([
                tf.sparse.to_dense(example['image/object/bbox/ymin']),
                tf.sparse.to_dense(example['image/object/bbox/xmin']),
                tf.sparse.to_dense(example['image/object/bbox/ymax']),
                tf.sparse.to_dense(example['image/object/bbox/xmax'])
            ], axis=-1)

            classes = tf.sparse.to_dense(example['image/object/class/label'])

            return image, {'bbox': bboxes, 'classes': classes}

        dataset = tf.data.TFRecordDataset([str(tfrecord_path)])
        dataset = dataset.map(parse_tfrecord_fn)
        if is_training:
            dataset = dataset.shuffle(1000).batch(8).repeat()
        else:
            dataset = dataset.batch(1)

        return dataset

def main():
    """Main training function"""
    print("TensorFlow Object Detection Training for Soldering Defects")
    print("=" * 60)

    # Check GPU
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"✓ GPU available: {len(gpus)} GPU(s)")
        for gpu in gpus:
            print(f"  - {gpu.name}")
    else:
        print("⚠ No GPU available - training will be slow")

    # Setup trainer
    trainer = SolderingDefectTrainer(
        annotations_dir="annotations",
        images_dir=".",
        output_dir="tf_model_output"
    )

    # Train model
    try:
        model = trainer.train(num_steps=10000)  # Reduced for faster training
        print("\n🎉 Training completed successfully!")
        print("Model saved and ready for deployment")

    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        print("\nAlternative: Use the existing GUI with improved detection algorithms")
        print("The current system provides real-time defect detection with edge detection")

if __name__ == "__main__":
    main()