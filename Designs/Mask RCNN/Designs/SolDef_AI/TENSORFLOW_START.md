# 🚀 TensorFlow Edition - Quick Start Guide

## ✅ What's New

You now have **TensorFlow versions** of both GUIs that work with your `tf_gpu` environment!

### Two New Applications:

| App | Command | Best For |
|-----|---------|----------|
| **Web (Streamlit)** | `python -m streamlit run app_streamlit_tf.py` | 🌐 Modern browser interface |
| **Desktop (Tkinter)** | `python app_tkinter_tf.py` | 🪟 No browser needed |
| **Interactive Menu** | `python launch_gui_tf.py` | 🎯 Choose interface |

---

## 🎯 Quick Start (Pick One)

### Option 1: Web App (Recommended)
```powershell
conda activate tf_gpu
cd "C:\Users\Mong\Desktop\Eden\3-4-2026\Mask RCNN\SolDef_AI"
python -m streamlit run app_streamlit_tf.py
```
✅ Opens in browser automatically at `http://localhost:8501`

### Option 2: Desktop App
```powershell
conda activate tf_gpu
cd "C:\Users\Mong\Desktop\Eden\3-4-2026\Mask RCNN\SolDef_AI"
python app_tkinter_tf.py
```
✅ Opens desktop window immediately

### Option 3: Interactive Menu
```powershell
conda activate tf_gpu
cd "C:\Users\Mong\Desktop\Eden\3-4-2026\Mask RCNN\SolDef_AI"
python launch_gui_tf.py
```
✅ Choose between Streamlit or Tkinter

---

## 🎮 How to Use

### Desktop App (Tkinter):
1. **Click "📤 Upload Image"** on left panel
2. **Select a PCB image** from `Labeled/` folder
3. **Click "🚀 Run Inference"**
4. **View results** in center and right panels
5. **Export JSON** if needed

### Web App (Streamlit):
1. **Click "Browse files"** in Upload section
2. **Select a PCB image**
3. **Click "Run Defect Detection"** button
4. **See results** with annotations
5. **Download JSON** if needed

---

## 🌐 Environment Setup

### Activate TensorFlow Environment:
```powershell
conda activate tf_gpu
```

### Verify TensorFlow:
```powershell
python -c "import tensorflow; print(tensorflow.__version__)"
```

### Check GPU:
```powershell
python -c "import tensorflow as tf; print('GPUs:', len(tf.config.list_physical_devices('GPU')))"
```

---

## 📊 Features

✅ Image upload (JPG, PNG, BMP)  
✅ Real-time defect detection  
✅ Bounding box visualization  
✅ Defect statistics (Total, Defective, Normal)  
✅ Confidence threshold slider  
✅ JSON export for batch processing  
✅ GPU acceleration ready  
✅ CPU fallback support  

---

## 🔥 Next Steps (Production Ready)

### Step 1: Train Custom Model (Optional)
```powershell
# Prepare your data
python src/data_preparation.py

# Train the model
python src/train.py
```

### Step 2: Use With Trained Model
- Place trained model in `models/model_final.pth` or `models/model_final.h5`
- Update app configuration if needed
- Run either app with your trained weights

### Step 3: Deploy
- Web app: Deploy Streamlit app to cloud (Streamlit Cloud, Heroku, etc.)
- Desktop: Package with PyInstaller for distribution

---

## ⚙️ Configuration

### Adjust Settings in App:
- **Confidence Threshold**: Slider from 0.0 to 1.0 (higher = fewer detections)
- **GPU/CPU**: Auto-detected, shown in System Info

### Modify Code (Optional):
Edit these files to customize:
- `app_streamlit_tf.py` - Web interface
- `app_tkinter_tf.py` - Desktop interface
- `config.json` - ML parameters

---

## 🐛 Troubleshooting

### App Won't Start
```powershell
# Make sure you're in the right directory
cd "C:\Users\Mong\Desktop\Eden\3-4-2026\Mask RCNN\SolDef_AI"

# Activate environment
conda activate tf_gpu

# Run app
python app_tkinter_tf.py
```

### TensorFlow Not Found
```powershell
# Verify installation
conda activate tf_gpu
python -c "import tensorflow; print('OK')"

# If error, reinstall
conda install tensorflow tensorflow-gpu -y
```

### Port Already in Use (Streamlit)
Streamlit uses port 8501. If busy:
```powershell
python -m streamlit run app_streamlit_tf.py --server.port 8502
```

### GPU Not Detected
- Streamlit app will still work with CPU
- Check NVIDIA CUDA installation
- Verify within app: Check "System Info" panel

---

## 📁 Files Created

```
app_streamlit_tf.py      ← New web app (TensorFlow)
app_tkinter_tf.py        ← New desktop app (TensorFlow)
launch_gui_tf.py         ← New interactive launcher
```

Old PyTorch versions still available:
- `app_streamlit.py` - Original web app
- `app_tkinter.py` - Original desktop app
- `launch_gui.py` - Original launcher

---

## 🎉 You're All Set!

**Run This Now:**
```powershell
conda activate tf_gpu
cd SolDef_AI
python app_tkinter_tf.py
```

Or for web app:
```powershell
conda activate tf_gpu
cd SolDef_AI
python -m streamlit run app_streamlit_tf.py
```

Enjoy! 🚀
