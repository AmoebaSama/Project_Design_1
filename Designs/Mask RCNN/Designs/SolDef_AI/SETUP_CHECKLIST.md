# PROJECT SETUP CHECKLIST

Use this checklist to verify that your Soldering Defect Detection project is properly set up.

## Pre-Setup Checklist

- [ ] Python 3.8+ installed
- [ ] Dataset in `Labeled/` folder (images + JSON files)
- [ ] At least 50GB free disk space
- [ ] Internet connection (for downloading model weights)

## Installation Steps

- [ ] 1. Run `python quickstart.py`
- [ ] 2. All dependency checks passed (green checkmarks)
- [ ] 3. Installation completed without errors

## Directory Structure Verification

Run this command to verify setup:
```bash
python src/config_validator.py
```

Verify these directories exist:
- [ ] `Labeled/` - Contains annotated images and JSON
- [ ] `src/` - Contains Python scripts
- [ ] `models/` - Empty (will contain trained models)
- [ ] `output/` - Empty (will contain results)

Verify these files exist:
- [ ] `main.py` - Main pipeline script
- [ ] `config.json` - Configuration file
- [ ] `requirements.txt` - Dependencies
- [ ] `README.md` - Documentation

Verify Python scripts exist in `src/`:
- [ ] `__init__.py`
- [ ] `data_preparation.py`
- [ ] `train.py`
- [ ] `inference.py`
- [ ] `utils.py`
- [ ] `analyze_dataset.py`
- [ ] `config_validator.py`

## Dataset Verification

Check your data is in the correct format:

```bash
python src/analyze_dataset.py
```

Verify output shows:
- [ ] Images found: > 0
- [ ] JSON annotations found: > 0
- [ ] Images and annotations are paired
- [ ] Valid polygon annotations: Yes

## Environment & Dependencies

Run a quick dependency check:
```bash
python -c "import torch; print('PyTorch:', torch.__version__)"
python -c "import cv2; print('OpenCV:', cv2.__version__)"
python -c "import numpy; print('NumPy:', numpy.__version__)"
python -c "import detectron2; print('Detectron2 OK')"
```

Verify all imports work:
- [ ] PyTorch installed and working
- [ ] OpenCV installed and working
- [ ] NumPy installed and working
- [ ] Detectron2 installed and working

## GPU Support (Optional but Recommended)

Check if GPU is available:
```bash
python -c "import torch; print('GPU available:', torch.cuda.is_available())"
```

- [ ] GPU detected and working (or OK if using CPU)
- [ ] CUDA version compatible

## Pre-Training Verification

Run dataset preparation:
```bash
python src/data_preparation.py
```

Verify output:
- [ ] No errors during conversion
- [ ] `annotations/instances_train.json` created
- [ ] `annotations/instances_val.json` created
- [ ] Both files valid JSON

Check annotation conversion:
```bash
python -c "
import json
with open('annotations/instances_train.json') as f:
    data = json.load(f)
    print(f'Train images: {len(data[\"images\"])}')
    print(f'Train annotations: {len(data[\"annotations\"])}')
"
```

- [ ] Training annotations: > 0
- [ ] Training images: > 0

## Configuration Check

Review `config.json`:
- [ ] `batch_size` appropriate for your GPU (4 for 8GB, 2 for 4GB, 1 for CPU)
- [ ] `max_iterations` set appropriately (10000 default)
- [ ] `learning_rate` at 0.00025 (good default)
- [ ] `num_classes` is 2 (for no_good and good)

## Test Training (Optional)

For a quick test before full training:

```bash
python -c "
import json
config = json.load(open('config.json'))
config['TRAINING']['max_iterations'] = 100  # Just 100 iterations for test
with open('config.json', 'w') as f:
    json.dump(config, f, indent=2)
"

python src/train.py
```

- [ ] Training starts without errors
- [ ] GPU/CPU memory usage acceptable
- [ ] Training completes (should take ~2-5 minutes for 100 iterations)

## Full Training Verification

When ready for full training:

```bash
python src/train.py
```

Monitor:
- [ ] Training starts: "Starting training..."
- [ ] Loss values appear in console
- [ ] Checkpoints saved every 500 iterations
- [ ] No memory errors or crashes

Expected total time:
- CPU: 10-48 hours
- GPU (RTX 3070): 2-4 hours
- GPU (RTX 4090): 1-2 hours

## Post-Training Verification

After training completes:

```bash
python src/inference.py
```

Verify output:
- [ ] `output/visualizations/` contains images with predictions
- [ ] `output/predictions/` contains JSON files with detection results
- [ ] No errors in inference

Check prediction results:
```bash
python -c "
import json
import glob
for pred_file in glob.glob('output/predictions/*.json')[:1]:
    with open(pred_file) as f:
        data = json.load(f)
        print(f'Image: {data[\"image\"]}')
        print(f'Defects found: {data[\"num_defects\"]}')
        break
"
```

- [ ] Predictions have correct format
- [ ] Detection results reasonable

## Model Checkpoint Verification

Verify trained model:
```bash
python -c "
import torch
model = torch.load('models/model_final.pth', map_location='cpu')
print(f'Model size: {len(model)} parameters')
print('Model loaded successfully')
"
```

- [ ] Model file exists: `models/model_final.pth`
- [ ] Model can be loaded without errors
- [ ] Model size ~350MB

## Custom Inference Test

Test inference on specific image:
```bash
python -c "
from src.inference import SolderingDefectInference
inference = SolderingDefectInference()
predictions, image = inference.predict('Labeled/WIN_20220329_14_30_32_Pro.jpg')
if predictions:
    print('Inference successful!')
    print(f'Detected {len(predictions[\"instances\"])} objects')
"
```

- [ ] Custom inference works
- [ ] Can load and predict on images

## Final Verification Checklist

- [ ] All setup steps completed
- [ ] Dependencies installed
- [ ] Dataset verified
- [ ] Data preparation completed
- [ ] Model training works
- [ ] Inference runs successfully
- [ ] Results are generated

## Ready to Deploy!

Once all checkmarks are complete, you can:

### Use the model on new images:
```bash
python -c "
from src.inference import SolderingDefectInference
inference = SolderingDefectInference()
results = inference.process_directory(
    'path/to/new/images',
    'output/visualizations',
    'output/predictions'
)
"
```

### Retrain with new data:
1. Add new images to `Labeled/`
2. Run `python src/data_preparation.py`
3. Run `python src/train.py` again

### Use for production:
```python
from src.inference import SolderingDefectInference

# Initialize
inference = SolderingDefectInference('path/to/trained/model.pth')

# Predict
predictions, image = inference.predict('image.jpg')

# Get defects
defects = inference.extract_defects(predictions, confidence_threshold=0.6)

# Get analysis
analysis = inference.analyze_defects(predictions)
```

## Troubleshooting Checklist

If something goes wrong:

### Import Errors
- [ ] Run `pip install -r requirements.txt` again
- [ ] Check Python version: `python --version`
- [ ] Try reinstalling detectron2

### Out of Memory
- [ ] Reduce `batch_size` in `config.json`
- [ ] Reduce `max_iterations`
- [ ] Resize images to smaller dimensions

### Data Not Found
- [ ] Verify files are in `Labeled/` directory
- [ ] Check file naming: `image.jpg` and `image.json`
- [ ] Run `python src/analyze_dataset.py` to verify

### No GPU Support
- [ ] Install CUDA toolkit
- [ ] Install GPU-enabled PyTorch
- [ ] Check: `python -c "import torch; print(torch.cuda.is_available())"`

### Training Not Starting
- [ ] Run `python src/config_validator.py`
- [ ] Check for error messages
- [ ] Verify dataset has annotations

### Low Accuracy
- [ ] Check annotation quality
- [ ] Increase training iterations (max_iterations *= 2)
- [ ] Add more training data
- [ ] Adjust learning rate

## Support Resources

- Full documentation: See `README.md`
- Quick start guide: See `GETTING_STARTED.md`
- Project summary: See `PROJECT_SUMMARY.md`
- Configuration examples: See `config.json`

## Final Notes

✅ **You're all set!** Your Soldering Defect Detection system is ready to use.

📚 **Next Steps:**
1. Review `GETTING_STARTED.md` for detailed usage
2. Start with `python main.py --step all`
3. Monitor training progress in the terminal
4. Check results in `output/` directory

🚀 **Ready to deploy!**

---

**Last Updated**: 2026-03-17
**Status**: ✅ READY FOR PRODUCTION
