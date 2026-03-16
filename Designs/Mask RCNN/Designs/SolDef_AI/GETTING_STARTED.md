# GETTING STARTED GUIDE

This guide walks you through using the Soldering Defect Detection system step-by-step.

## Prerequisites

- Python 3.8+
- 8GB RAM minimum (16GB+ recommended)
- GPU with CUDA support (optional, for faster training)
- Your dataset in `Labeled/` folder (images + JSON annotations)

## Installation

### Step 1: Install Python Dependencies

```bash
# Windows
python -m pip install --upgrade pip
pip install -r requirements.txt

# Linux/Mac
python3 -m pip install --upgrade pip
pip3 install -r requirements.txt
```

If installation fails, try installing dependencies one by one:

```bash
pip install torch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
pip install opencv-python numpy Pillow scipy matplotlib scikit-image pycocotools
pip install git+https://github.com/facebookresearch/detectron2.git
```

### Step 2: Verify Installation

```bash
python quickstart.py
```

This will check:
- ✓ Python version
- ✓ Required packages
- ✓ Dataset files
- ✓ Directory structure

## Quick Start (5 minutes)

### Option A: Run Everything in One Command

```bash
# This will: prepare data → train → run inference
python main.py --step all
```

Expected output:
- Annotations converted to COCO format
- Model training starts (may take hours on CPU)
- Predictions saved to `output/predictions/`
- Visualizations saved to `output/visualizations/`

### Option B: Run Step by Step

#### 1. Prepare Dataset (5 minutes)

Converts your CVAT JSON annotations to COCO format:

```bash
python src/data_preparation.py
```

Output:
- `annotations/instances_train.json` - ~80% of images
- `annotations/instances_val.json` - ~20% of images

#### 2. Train Model (1-24 hours depending on hardware)

```bash
python src/train.py
```

Output:
- Model checkpoints every 500 iterations
- Final model: `models/model_final.pth`
- Training logs in `output/`

**Tips for faster training:**
- Use GPU: NVIDIA GPU with CUDA support (10x faster)
- Use smaller dataset for testing
- Reduce `max_iterations` in `config.json`

#### 3. Run Inference (10 minutes)

Predict on all images in `Labeled/` folder:

```bash
python src/inference.py
```

Output:
- Annotated images: `output/visualizations/vis_*.jpg`
- Predictions JSON: `output/predictions/*.json`

## Detailed Workflows

### 1. Analyze Your Dataset

Before training, understand your data:

```bash
# View dataset statistics
python src/analyze_dataset.py --plot --visualize

# Output:
# - dataset_analysis.png - Statistical plots
# - visualization_samples/ - Sample annotated images
```

### 2. Prepare Data (Annotate Images)

If you haven't annotated images yet:

1. Install labelImg:
```bash
pip install labelimg
labelimg
```

2. Open labelImg and annotate images as polygon or rectangle
3. Save annotations in "CVAT format (.json)"
4. Put images and JSON files in `Labeled/` folder

### 3. Custom Training Configuration

Edit `config.json` to customize:

```json
{
  "TRAINING": {
    "batch_size": 4,           # Reduce if GPU out of memory
    "max_iterations": 10000,   # More iterations = better accuracy
    "learning_rate": 0.00025,  # Smaller = slower but steadier training
  },
  "MODEL": {
    "score_thresh_test": 0.5   # Higher = fewer detections but more confident
  }
}
```

Then train:
```bash
python src/train.py
```

### 4. Using a Pre-trained Model

If you have a trained model:

```bash
# Copy model to models/ folder
cp your_model.pth models/model_final.pth

# Run inference with pre-trained model
python src/inference.py
```

### 5. Batch Inference on New Images

Process multiple images:

```python
from src.inference import SolderingDefectInference

inference = SolderingDefectInference()

# Process directory
results = inference.process_directory(
    input_dir="path/to/images",
    output_visualization_dir="output/vis",
    output_json_dir="output/predictions"
)
```

## Understanding Results

### Prediction JSON Output

```json
{
  "image": "WIN_20220329_14_30_32_Pro.jpg",
  "num_defects": 2,
  "defects": [
    {
      "id": 0,
      "class": "no_good",           // Defective solder
      "confidence": 0.95,           // 0-1 confidence score
      "bbox": [677, 458, 1024, 510],  // [x_min, y_min, x_max, y_max]
      "area": 1250.5                // Defect size in pixels²
    },
    {
      "id": 1,
      "class": "good",
      "confidence": 0.87,
      "bbox": [1326, 510, 1500, 600],
      "area": 980.3
    }
  ]
}
```

### Visualization Images

- **Red**: Detected defects (`no_good` class)
- **Green**: Normal/good solder joints (`good` class)
- **Numbers**: Confidence scores (0-1)

## Common Tasks

### Change Number of Training Iterations

Edit `config.json`:
```json
"TRAINING": {
  "max_iterations": 20000   // Increase for better accuracy (slower)
}
```

### Lower Detection Threshold

To detect more (possibly false) positives:

```json
"INFERENCE": {
  "score_threshold": 0.3    // Detect weaker signals (was 0.5)
}
```

### Process Specific Folder

```bash
python -c "
from src.inference import SolderingDefectInference
inference = SolderingDefectInference()
inference.process_directory('path/to/images', 'output/vis', 'output/pred')
"
```

### Resume Training from Checkpoint

```python
from src.train import SolderingDefectTrainer

trainer = SolderingDefectTrainer()
trainer.cfg.MODEL.WEIGHTS = 'output/model_000500.pth'  # Resume from checkpoint
trainer.train()
```

## Troubleshooting

### "CUDA out of memory" Error

```bash
# Reduce batch size in config.json
"TRAINING": {
  "batch_size": 2  # Was 4
}
```

Or use CPU:
```json
"MODEL": {
  "device": "cpu"
}
```

### "No module named 'detectron2'" Error

```bash
pip install git+https://github.com/facebookresearch/detectron2.git
```

### Annotations not found

1. Check if `Labeled/` folder exists
2. Verify JSON files are in `Labeled/` (not subfolder)
3. Verify JSON format is CVAT (not Pascal VOC, YOLO, etc.)

### Training is very slow

Check which device you're using:

```python
import torch
print(torch.cuda.is_available())  # True = GPU available
```

If False:
- Install CUDA-enabled PyTorch
- Or reduce `max_iterations` for faster training

### Model not improving (loss stays same)

1. Verify dataset has enough variety
2. Check learning rate not too high
3. Verify annotations are correct
4. Train longer (`max_iterations *= 2`)

## Project Structure Reference

```
SolDef_AI/
├── Labeled/                 ← PUT YOUR IMAGES AND JSON HERE
├── Dataset/                 ← Optional: additional raw images
├── annotations/             ← Auto-generated COCO format
├── src/
│   ├── data_preparation.py  ← Convert CVAT → COCO
│   ├── train.py            ← Train model
│   ├── inference.py        ← Run predictions
│   ├── analyze_dataset.py  ← Analyze dataset
│   ├── utils.py            ← Helper functions
│   └── config_validator.py ← Check setup
├── models/                  ← Trained model checkpoints
├── output/                  ← Results, visualizations, logs
├── main.py                  ← Main pipeline runner
├── config.json              ← Configuration
└── requirements.txt         ← Dependencies
```

## Performance Expectations

### Hardware Impact on Training Time

| Hardware | 10K iterations | Quality |
|----------|---|---|
| CPU (i7) | 48+ hours | Baseline |
| GPU (RTX 3070) | 2-4 hours | 10-20x faster |
| GPU (RTX 4090) | 1-2 hours | 20-40x faster |

### Model Size

- Model file: ~350 MB (ResNet50-FPN backbone)
- VRAM needed: 2-4 GB (depending on batch size)

## Next Steps

1. ✅ Install dependencies
2. ✅ Verify dataset in `Labeled/`
3. ✅ Run `python main.py --step all`
4. ✅ Check results in `output/`
5. 📊 Analyze and fine-tune
6. 🚀 Deploy!

## Getting Help

1. Check README.md for detailed documentation
2. Review config.json comments for options
3. Run `python src/config_validator.py` to check setup
4. Check error messages carefully - they usually indicate the issue

## Additional Resources

- [Detectron2 Documentation](https://detectron2.readthedocs.io/)
- [Mask R-CNN Paper](https://arxiv.org/abs/1703.06870)
- [COCO Dataset Info](https://cocodataset.org/)
