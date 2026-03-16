# PCB Defect Detector - GUI Applications

This directory contains two user-friendly graphical interfaces for the Mask R-CNN soldering defect detection system.

## 🚀 Quick Start

### Option 1: Streamlit Web App (Recommended)
```bash
python -m streamlit run app_streamlit.py
```

Or double-click: `launch_streamlit.bat` (Windows)

### Option 2: Tkinter Desktop App
```bash
python app_tkinter.py
```

Or double-click: `launch_tkinter.bat` (Windows)

### Option 3: Interactive Launcher
```bash
python launch_gui.py
```

---

## 📊 Comparison

| Feature | Streamlit | Tkinter |
|---------|-----------|---------|
| **Interface** | Web-based (browser) | Desktop window |
| **Visualizations** | ⭐⭐⭐⭐⭐ Excellent | ⭐⭐⭐⭐ Good |
| **Ease of Use** | ⭐⭐⭐⭐⭐ Very easy | ⭐⭐⭐⭐ Easy |
| **Export** | JSON, easy download | JSON, file dialog |
| **Real-time Updates** | ⭐⭐⭐⭐⭐ Great | ⭐⭐⭐⭐ Good |
| **Batch Processing** | ✅ Ready | 🔧 Limited |
| **Installation** | `pip install streamlit` | Built-in |
| **Browser Needed** | ✅ Yes | ❌ No |
| **Lightweight** | ❌ Needs server | ✅ Very light |

**Recommendation**: Use **Streamlit** for best experience. Use **Tkinter** if you prefer a traditional desktop app.

---

## 🌐 Streamlit Web App (`app_streamlit.py`)

### Features
- 🎨 Modern, responsive web interface
- 📤 Drag-and-drop image upload
- 🖼️ Side-by-side image comparison
- 📊 Real-time statistics and metrics
- 🎯 Confidence threshold slider
- 💾 One-click JSON export
- 🔧 Advanced settings (optional)
- 📱 Mobile-friendly responsive design

### Usage

1. **Start the app**:
   ```bash
   python -m streamlit run app_streamlit.py
   ```
   
2. **Open in browser**: `http://localhost:8501`

3. **Upload image**:
   - Click "Choose an image to analyze"
   - Select JPG, PNG, or BMP image
   
4. **Configure settings** (optional):
   - Adjust confidence threshold slider
   - View system info (GPU/CPU)
   
5. **View results**:
   - Original and annotated images side-by-side
   - Defect count and statistics
   - Detailed defect list with confidence scores
   
6. **Export results**:
   - Click "Download Results (JSON)"
   - Results saved to your Downloads folder

### Installation
```bash
pip install streamlit
```

### Requirements
- Python 3.8+
- Streamlit
- torch, torchvision
- opencv-python
- detectron2
- PIL (Pillow)
- numpy

---

## 🖥️ Tkinter Desktop App (`app_tkinter.py`)

### Features
- 🪟 Traditional desktop window interface
- 📤 File dialog for image selection
- 🖼️ Split-panel layout
- 📊 Built-in statistics display
- 🎚️ Confidence threshold slider
- 📋 Defect list table view
- 💾 Direct file export to disk
- 🔧 Threading for non-blocking UI

### Usage

1. **Start the app**:
   ```bash
   python app_tkinter.py
   ```

2. **Upload image**:
   - Click "📤 Upload Image" button
   - Select image file
   
3. **Adjust settings**:
   - Move confidence threshold slider (0-1)
   - View system info on left panel
   
4. **Run inference**:
   - Click "🚀 Run Inference" button
   - Wait for processing (shows in status bar)
   
5. **View results**:
   - Original image on left
   - Annotated image with defects on right
   - Defect list in table on right panel
   
6. **Export results**:
   - Click "💾 Export Results (JSON)" button
   - Choose save location
   - JSON file created with all detection data

### Installation
```bash
# Tkinter is included with Python
# Just need the ML dependencies:
pip install torch torchvision opencv-python detectron2 pillow numpy
```

### Requirements
- Python 3.8+ (with Tkinter)
- opencv-python
- PIL (Pillow) with ImageTk
- torch, torchvision
- detectron2
- numpy

---

## 🎯 How to Use Both

### First Time?
1. Run `launch_gui.py` - interactive menu
2. Choose your preferred interface
3. Follow on-screen instructions

### Streamlit Preference
```bash
# One command
python -m streamlit run app_streamlit.py

# Or double-click (Windows)
launch_streamlit.bat
```

### Tkinter Preference
```bash
# One command
python app_tkinter.py

# Or double-click (Windows)
launch_tkinter.bat
```

---

## 📋 Common Tasks

### Upload an Image
**Streamlit**: Drag-drop or click "Choose an image"
**Tkinter**: Click "📤 Upload Image" button

### Adjust Detection Sensitivity
Both apps have **Confidence Threshold** slider (0 = everything, 1 = only very confident)

**Streamlit**: Sidebar slider
**Tkinter**: Left panel slider

### View Detection Results
**Streamlit**: 
- Original vs Annotated side-by-side
- Defect boxes with confidence
- Expandable detailed list

**Tkinter**:
- Original on left, annotated on right
- Statistics panel
- Defect list in table

### Export Results
**Streamlit**: "📥 Download Results (JSON)" button (auto-downloads)
**Tkinter**: "💾 Export Results (JSON)" button (file dialog)

### View System Info
**Streamlit**: Settings sidebar
**Tkinter**: Left panel "System Info" section

---

## 🔧 Troubleshooting

### Streamlit App Won't Start
```bash
# Install streamlit
pip install streamlit

# Verify installation
python -c "import streamlit; print(streamlit.__version__)"

# Run with verbose output
python -m streamlit run app_streamlit.py --logger.level=debug
```

### Tkinter App Won't Start
```bash
# Check Python has Tkinter
python -c "import tkinter; print('Tkinter available')"

# On Linux, may need to install
sudo apt-get install python3-tk  # Ubuntu/Debian
brew install python-tk  # macOS
```

### Model Not Found
Both apps look for `models/model_final.pth`. If not found:
1. Train the model first: `python src/train.py`
2. Or use pretrained COCO weights

### GPU Not Detected
Both apps will fall back to CPU if GPU unavailable. To check:
```bash
python -c "import torch; print('GPU:', torch.cuda.is_available())"
```

### Out of Memory
Reduce image size or batch size in code

---

## 📊 JSON Export Format

Both apps export in this format:

```json
{
  "filename": "pcb_image.jpg",
  "total_detections": 2,
  "defective_count": 1,
  "normal_count": 1,
  "defects": [
    {
      "id": 0,
      "class": "No Good (Defective)",
      "confidence": 0.95,
      "bbox": [100, 150, 200, 250],
      "area": 5000.0
    },
    {
      "id": 1,
      "class": "Good (Normal)",
      "confidence": 0.87,
      "bbox": [300, 200, 400, 300],
      "area": 10000.0
    }
  ]
}
```

---

## 🎨 Visualization Colors

Both apps use same color scheme:

- **Red** 🔴 = Defective / No Good
- **Green** 🟢 = Normal / Good

Confidence scores shown above each detection.

---

## ⚡ Performance

### Streamlit
- Server overhead: ~500MB RAM
- First load: ~5 seconds
- Inference: 2-60 seconds (CPU/GPU)
- Excellent for continuous use

### Tkinter
- Minimal overhead: ~100MB RAM
- First load: <1 second
- Inference: 2-60 seconds (CPU/GPU)
- Best for quick single images

**GPU Speedup**: 10-40x faster on NVIDIA GPU

---

## 📚 Examples

### Using Streamlit
```bash
# In terminal
$ python -m streamlit run app_streamlit.py

# In browser (auto-opens)
http://localhost:8501

# Upload image → Adjust confidence → See results → Download JSON
```

### Using Tkinter
```bash
# In terminal
$ python app_tkinter.py

# Window opens
# Upload image → Run inference → See results → Export

# Or double-click
launch_tkinter.bat
```

---

## 🚀 Suggested Workflow

1. **First time setup**:
   ```bash
   python quickstart.py           # Verify setup
   python src/data_preparation.py # Prepare data
   python src/train.py            # Train model
   ```

2. **Use the GUI**:
   ```bash
   python -m streamlit run app_streamlit.py  # Web interface
   # OR
   python app_tkinter.py          # Desktop interface
   ```

3. **Test your images**:
   - Upload PCB image
   - See instant results
   - Export defect reports

---

## 📞 Support

- **Installation issues**: Check requirements in main README.md
- **Model not found**: Train with `python src/train.py`
- **GPU not working**: Check torch: `python -c "import torch; print(torch.cuda.is_available())"`
- **App crashes**: Check error in terminal/console window

---

## 🎯 Next Steps

Choose your interface:

### 🌐 Try Streamlit (Recommended)
```bash
python -m streamlit run app_streamlit.py
```

### 🖥️ Try Tkinter (Desktop)
```bash
python app_tkinter.py
```

### 🚀 See All Options
```bash
python launch_gui.py
```

---

**Enjoy your PCB Defect Detection System!** 🎉

For detailed ML information, see main `README.md`.
For training info, see `GETTING_STARTED.md`.
