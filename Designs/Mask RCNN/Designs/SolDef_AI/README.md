# Soldering Defect Detection using Mask R-CNN

This project implements a **Mask R-CNN**-based instance segmentation model for detecting and classifying soldering defects on PCBs (Printed Circuit Boards). It can identify defective solder joints and distinguish them from good solder joints.

## Project Structure

```
SolDef_AI/
├── Labeled/                 # Annotated images with JSON labels (CVAT format)
├── Dataset/                 # Additional dataset folders (CS1-CS7)
├── annotations/             # COCO format annotations (generated)
├── src/                     # Source code
│   ├── data_preparation.py  # Convert CVAT JSON to COCO format
│   ├── train.py             # Training script using Detectron2
│   ├── inference.py         # Inference and evaluation script
│   └── __init__.py
├── models/                  # Trained model checkpoints
├── output/                  # Training outputs and visualizations
├── main.py                  # Main pipeline orchestrator
├── config.json              # Configuration file
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## Features

✅ **Full Mask R-CNN Implementation** - Instance segmentation for precise defect localization
✅ **CVAT Format Support** - Reads labelImg/CVAT JSON annotations directly
✅ **COCO Format Conversion** - Converts annotations to standard COCO dataset format
✅ **Detectron2 Framework** - Uses Facebook's modern Detectron2 library
✅ **GPU Acceleration** - CUDA support for faster training and inference
✅ **Data Augmentation** - Built-in augmentation strategies
✅ **Visualization** - Generates prediction visualizations
✅ **JSON Export** - Exports detection results as JSON

## Installation

### 1. Prerequisites
- Python 3.8+
- CUDA 11.0+ (for GPU support, optional)
- ~8GB RAM minimum (16GB+ recommended for training)

### 2. Install Dependencies

```bash
# Option A: Using pip
pip install -r requirements.txt

# Option B: Manual installation (if above fails)
pip install torch==2.0.1 torchvision==0.15.2 -f https://download.pytorch.org/whl/cu118/torch_stable.html
pip install opencv-python numpy Pillow scipy matplotlib scikit-image pycocotools
pip install "git+https://github.com/facebookresearch/detectron2.git"
```

### 3. Verify Installation

```bash
python -c "import torch; print(f'PyTorch version: {torch.__version__}')"
python -c "import detectron2; print('Detectron2 installed successfully')"
```

## Quick Start

### Option 1: Run Complete Pipeline

```bash
# Run all steps: data preparation → training → inference
python main.py --step all

# Or run specific steps
python main.py --step prepare  # Only prepare data
python main.py --step train    # Only train model
python main.py --step inference  # Only run inference
```

### Option 2: Run Steps Individually

#### Step 1: Data Preparation (Convert CVAT to COCO format)

```bash
python src/data_preparation.py
```

This will:
- Read all annotations from `Labeled/` folder
- Convert them to COCO format
- Split into 80% train and 20% validation
- Save annotations to `annotations/` folder

Output files:
- `annotations/instances_train.json` - Training annotations
- `annotations/instances_val.json` - Validation annotations

#### Step 2: Train Mask R-CNN Model

```bash
python src/train.py
```

This will:
- Load COCO annotations
- Initialize Mask R-CNN with ResNet50-FPN backbone
- Train for 10,000 iterations
- Save checkpoints every 500 iterations
- Evaluate on validation set
- Save final model to `models/model_final.pth`

Training parameters can be modified in `config.json` or directly in the trainer class.

#### Step 3: Run Inference

```bash
python src/inference.py
```

This will:
- Load trained model
- Run predictions on `Labeled/` images
- Generate visualization images (with bounding boxes and masks)
- Save detection results as JSON
- Output statistics

Outputs:
- `output/visualizations/` - Annotated images
- `output/predictions/` - JSON detection results

## Configuration

Edit `config.json` to customize training parameters:

```json
{
  "TRAINING": {
    "batch_size": 4,              # Increase for faster training (if GPU memory allows)
    "num_workers": 4,             # Number of data loading workers
    "max_iterations": 10000,      # Total training iterations
    "learning_rate": 0.00025,     # Initial learning rate
    "lr_schedule": {
      "steps": [5000, 8000],      # When to reduce learning rate
      "gamma": 0.1                # Learning rate reduction factor
    }
  },
  "MODEL": {
    "num_classes": 2,             # Number of classes (no_good, good)
    "score_thresh_test": 0.5      # Confidence threshold for predictions
  },
  "INFERENCE": {
    "score_threshold": 0.5,       # Minimum confidence for reported detections
    "nms_threshold": 0.5          # Non-maximum suppression threshold
  }
}
```

## Dataset Format

### Input Format (CVAT/labelImg JSON)

The `Labeled/` folder contains paired images and JSON annotations:

```
WIN_20220329_14_30_32_Pro.jpg
WIN_20220329_14_30_32_Pro.json
```

JSON structure:
```json
{
  "version": "4.5.7",
  "shapes": [
    {
      "label": "no_good",
      "points": [[x1, y1], [x2, y2], [x3, y3], ...]
    },
    {
      "label": "good",
      "points": [[x1, y1], [x2, y2], ...]
    }
  ]
}
```

### Internal Format (COCO)

After data preparation, annotations are converted to COCO format:

```json
{
  "images": [{"id": 1, "file_name": "...", "height": ..., "width": ...}],
  "annotations": [
    {
      "id": 1,
      "image_id": 1,
      "category_id": 1,
      "bbox": [x, y, width, height],
      "area": ...,
      "segmentation": {...}
    }
  ],
  "categories": [
    {"id": 1, "name": "no_good"},
    {"id": 2, "name": "good"}
  ]
}
```

## Model Architecture

### Mask R-CNN (ResNet50-FPN)

```
Input Image
    ↓
Backbone (ResNet50)
    ↓
FPN (Feature Pyramid Network)
    ↓
RPN (Region Proposal Network)
    ↓
ROI Align + ROI Head
    ├→ Classification Head (class prediction)
    └→ Mask Head (instance segmentation)
    ↓
Output
├── Bounding Boxes
├── Class Predictions
└── Instance Masks
```

## Training

### Hardware Requirements

- **GPU**: NVIDIA GPU with CUDA support (4GB+ VRAM recommended)
- **CPU**: Intel i7 or equivalent
- **RAM**: 16GB+
- **Storage**: 50GB (for dataset + models)

### Training Tips

1. **GPU Out of Memory**: Reduce `batch_size` in config.json
2. **Slow Training**: Increase `num_workers` or enable GPU
3. **Poor Accuracy**: 
   - Increase training iterations
   - Check if annotations are correct
   - Adjust learning rate
   - Add more training data

### Monitoring Training

Training logs are saved in `output/logs/`. Check these files to monitor:
- Loss curves
- Learning rate schedule
- Validation metrics

## Inference & Evaluation

### Prediction Output Format

JSON predictions include:

```json
{
  "image": "filename.jpg",
  "num_defects": 2,
  "defects": [
    {
      "id": 0,
      "class": "no_good",
      "confidence": 0.95,
      "bbox": [x1, y1, x2, y2],
      "area": 1250.5
    },
    {
      "id": 1,
      "class": "good",
      "confidence": 0.87,
      "bbox": [x3, y3, x4, y4],
      "area": 980.3
    }
  ]
}
```

### Visualization

Predictions are visualized with:
- Red boxes/masks for `no_good` (defective)
- Green boxes/masks for `good` (normal)
- Confidence scores displayed above each detection

## Advanced Usage

### Custom Model Configuration

```python
from src.train import SolderingDefectTrainer

trainer = SolderingDefectTrainer()

# Modify configuration
trainer.cfg.SOLVER.MAX_ITER = 20000
trainer.cfg.SOLVER.BASE_LR = 0.0001
trainer.cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.6

# Train
trainer.train()
```

### Custom Inference

```python
from src.inference import SolderingDefectInference

inference = SolderingDefectInference(
    model_weights_path="path/to/model.pth"
)

predictions, image = inference.predict("test_image.jpg")
defects = inference.extract_defects(predictions, confidence_threshold=0.6)
```

## Troubleshooting

### ImportError: No module named 'detectron2'

```bash
pip install "git+https://github.com/facebookresearch/detectron2.git"
```

### CUDA Out of Memory

1. Reduce batch size: `SOLVER.IMS_PER_BATCH = 2`
2. Reduce image size: Crop/resize images to smaller dimensions
3. Use CPU: Set `MODEL.DEVICE = "cpu"` in config

### No annotations found

1. Verify JSON files exist in `Labeled/` folder
2. Check JSON format matches CVAT structure
3. Ensure image and JSON files have same name

### Poor detection accuracy

1. Check annotation quality
2. Increase training iterations
3. Verify class labels are correct
4. Ensure sufficient training data (>100 images recommended)

## Performance Metrics

After training, evaluation metrics are saved in `output/`:

- **mAP (mean Average Precision)** - Overall detection quality
- **mAP@50** - Precision at IoU=0.50
- **mAP@75** - Precision at IoU=0.75
- **AR (Average Recall)** - Detection coverage
- **Mask AP** - Segmentation quality

## File Locations

| Item | Location |
|------|----------|
| Input Images | `./Labeled/` |
| Annotations | `./Labeled/*.json` |
| COCO Annotations | `./annotations/` |
| Trained Model | `./models/model_final.pth` |
| Outputs | `./output/` |
| Visualizations | `./output/visualizations/` |
| Predictions | `./output/predictions/` |
| Training Logs | `./output/logs/` |

## Next Steps

1. ✅ Run data preparation
2. ✅ Train the model
3. ✅ Evaluate on validation set
4. ✅ Run inference on test images
5. 📊 Analyze results and refine
6. 🚀 Deploy to production

## References

- **Mask R-CNN Paper**: [He et al., 2017](https://arxiv.org/abs/1703.06870)
- **Detectron2 Documentation**: https://detectron2.readthedocs.io/
- **COCO Dataset Format**: https://cocodataset.org/

## License

This project is provided as-is for research and educational purposes.

## Support

For issues or questions:
1. Check the Troubleshooting section
2. Review config.json parameters
3. Check log files in `output/logs/`
4. Verify dataset format and integrity
