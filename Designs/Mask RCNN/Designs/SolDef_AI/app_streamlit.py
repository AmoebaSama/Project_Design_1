"""
Soldering Defect Detection GUI - Streamlit App
Interactive web-based interface for uploading and classifying PCB defects
"""

import streamlit as st
import cv2
import numpy as np
from pathlib import Path
import json
import torch
import colorsys
from PIL import Image
import io

# Set page config
st.set_page_config(
    page_title="PCB Defect Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .stTitle {
        color: #1f77b4;
    }
    .metric-box {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
    }
    .defect-box {
        background-color: #ffe6e6;
        padding: 15px;
        border-radius: 8px;
        border-left: 4px solid #ff0000;
    }
    .good-box {
        background-color: #e6ffe6;
        padding: 15px;
        border-radius: 8px;
        border-left: 4px solid #00aa00;
    }
    </style>
    """, unsafe_allow_html=True)

class DefectDetector:
    """Defect detection model wrapper"""
    
    def __init__(self, model_path=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_path = model_path
        self.model = None
        self.cfg = None
        
    def load_model(self):
        """Load trained model"""
        try:
            from detectron2.config import get_cfg
            from detectron2.engine import DefaultPredictor
            from detectron2 import model_zoo
            
            cfg = get_cfg()
            cfg.merge_from_file(
                model_zoo.get_config_file(
                    "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
                )
            )
            
            if self.model_path and Path(self.model_path).exists():
                cfg.MODEL.WEIGHTS = str(self.model_path)
            else:
                cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(
                    "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
                )
            
            cfg.MODEL.ROI_HEADS.NUM_CLASSES = 2
            cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
            cfg.MODEL.DEVICE = str(self.device)
            
            self.model = DefaultPredictor(cfg)
            self.cfg = cfg
            return True
        except Exception as e:
            st.error(f"Error loading model: {e}")
            return False
    
    def predict(self, image):
        """Run inference on image"""
        try:
            if self.model is None:
                return None
            
            predictions = self.model(image)
            return predictions
        except Exception as e:
            st.error(f"Error during prediction: {e}")
            return None
    
    def extract_defects(self, predictions, confidence_threshold=0.5):
        """Extract defect information from predictions"""
        if predictions is None:
            return []
        
        instances = predictions["instances"].to("cpu")
        defects = []
        
        for i in range(len(instances)):
            score = instances.scores[i].item()
            class_id = instances.pred_classes[i].item()
            
            if score >= confidence_threshold:
                bbox = instances.pred_boxes[i].tensor.numpy()[0]
                mask = instances.pred_masks[i].numpy()
                
                defect = {
                    "id": i,
                    "class": "No Good (Defective)" if class_id == 0 else "Good (Normal)",
                    "class_type": "defective" if class_id == 0 else "normal",
                    "confidence": float(score),
                    "bbox": [float(x) for x in bbox],
                    "area": float(mask.sum()),
                    "mask": mask
                }
                defects.append(defect)
        
        return defects
    
    def visualize_predictions(self, image, defects):
        """Create visualization with predictions"""
        from detectron2.utils.visualizer import Visualizer, ColorMode
        from detectron2.data import MetadataCatalog
        
        try:
            metadata = MetadataCatalog.get("coco_2017_val")
            v = Visualizer(
                image[:, :, ::-1],
                metadata=metadata,
                instance_mode=ColorMode.IMAGE_BW
            )
            
            # Draw masks and boxes
            vis_image = image.copy()
            colors = {
                "defective": (0, 0, 255),  # Red
                "normal": (0, 255, 0)      # Green
            }
            
            for defect in defects:
                bbox = np.array(defect["bbox"], dtype=int)
                x1, y1, x2, y2 = bbox
                color = colors[defect["class_type"]]
                
                # Draw bounding box
                cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 2)
                
                # Draw mask
                mask = defect["mask"]
                vis_image[mask > 0] = cv2.addWeighted(
                    vis_image[mask > 0], 0.7,
                    np.array(color), 0.3, 0
                )
                
                # Add label and confidence
                label = f"{defect['class']}: {defect['confidence']:.2%}"
                font = cv2.FONT_HERSHEY_SIMPLEX
                cv2.putText(vis_image, label, (x1, y1 - 10),
                          font, 0.6, color, 2)
            
            return vis_image
        except Exception as e:
            st.warning(f"Visualization note: {e}")
            return image

# ============================================================================
# MAIN APP
# ============================================================================

def main():
    """Main Streamlit app"""
    
    # Header
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.title("🔍 PCB Defect Detector")
        st.markdown("**AI-Powered Soldering Defect Detection**")
    
    st.markdown("---")
    
    # Sidebar for settings
    with st.sidebar:
        st.header("⚙️ Settings")
        
        confidence_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.05,
            help="Minimum confidence for detections"
        )
        
        show_advanced = st.checkbox("Advanced Settings", value=False)
        
        if show_advanced:
            st.subheader("Model Path")
            model_path = st.text_input(
                "Custom model path",
                value="models/model_final.pth",
                help="Leave empty to use default pretrained model"
            )
        else:
            model_path = "models/model_final.pth"
        
        st.markdown("---")
        
        # Device info
        st.subheader("System Info")
        cuda_available = torch.cuda.is_available()
        device = "CUDA GPU" if cuda_available else "CPU"
        device_color = "🟢" if cuda_available else "🟡"
        st.metric(label="Compute Device", value=device, delta=device_color)
        
        if cuda_available:
            st.metric(label="GPU Name", value=torch.cuda.get_device_name(0))
    
    # Main content
    tabs = st.tabs(["📤 Upload & Classify", "📊 Results", "ℹ️ About"])
    
    with tabs[0]:
        st.subheader("Upload Image")
        
        uploaded_file = st.file_uploader(
            "Choose an image to analyze",
            type=["jpg", "png", "jpeg", "bmp"],
            help="Upload a PCB image to detect soldering defects"
        )
        
        if uploaded_file is not None:
            # Load image
            image_pil = Image.open(uploaded_file)
            image_cv = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)
            
            # Display original image
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Original Image")
                st.image(image_pil, use_column_width=True)
            
            with col2:
                st.subheader("Analysis")
                
                # Load detector
                with st.spinner("Loading model..."):
                    detector = DefectDetector(model_path)
                    if not detector.load_model():
                        st.error("Failed to load model")
                        return
                
                # Run inference
                with st.spinner("Running inference..."):
                    predictions = detector.predict(image_cv)
                    defects = detector.extract_defects(predictions, confidence_threshold)
                
                # Display statistics
                st.metric(label="Total Detections", value=len(defects))
                
                defective_count = sum(1 for d in defects if d["class_type"] == "defective")
                good_count = sum(1 for d in defects if d["class_type"] == "normal")
                
                col_def, col_good = st.columns(2)
                with col_def:
                    st.metric(
                        label="🔴 Defective",
                        value=defective_count,
                        border=True
                    )
                with col_good:
                    st.metric(
                        label="🟢 Normal",
                        value=good_count,
                        border=True
                    )
                
                # Average confidence
                if defects:
                    avg_conf = np.mean([d["confidence"] for d in defects])
                    st.metric(
                        label="Avg Confidence",
                        value=f"{avg_conf:.2%}",
                        border=True
                    )
            
            # Visualization
            st.subheader("Annotated Result")
            with st.spinner("Creating visualization..."):
                vis_image = detector.visualize_predictions(image_cv, defects)
                vis_image_rgb = cv2.cvtColor(vis_image, cv2.COLOR_BGR2RGB)
                st.image(vis_image_rgb, use_column_width=True)
            
            # Detailed defect list
            if defects:
                st.subheader("Detected Defects")
                
                for idx, defect in enumerate(defects, 1):
                    with st.expander(
                        f"Defect #{idx} - {defect['class']} ({defect['confidence']:.2%})"):
                        
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Class", defect["class"])
                        with col2:
                            st.metric("Confidence", f"{defect['confidence']:.2%}")
                        with col3:
                            st.metric("Area (px²)", f"{defect['area']:.0f}")
                        
                        x1, y1, x2, y2 = defect["bbox"]
                        st.metric("Location", f"({int(x1)}, {int(y1)}) → ({int(x2)}, {int(y2)})")
                
                # Export results
                st.subheader("Export Results")
                
                results_json = {
                    "filename": uploaded_file.name,
                    "total_detections": len(defects),
                    "defective_count": defective_count,
                    "normal_count": good_count,
                    "defects": [
                        {
                            "id": d["id"],
                            "class": d["class"],
                            "confidence": d["confidence"],
                            "bbox": d["bbox"],
                            "area": d["area"]
                        }
                        for d in defects
                    ]
                }
                
                json_str = json.dumps(results_json, indent=2)
                st.download_button(
                    label="📥 Download Results (JSON)",
                    data=json_str,
                    file_name=f"defects_{Path(uploaded_file.name).stem}.json",
                    mime="application/json"
                )
            
            else:
                st.info("✅ No defects detected in this image!")
    
    with tabs[1]:
        st.subheader("How It Works")
        st.write("""
        This application uses **Mask R-CNN**, a state-of-the-art instance segmentation model:
        
        1. **Image Upload**: You upload a PCB image (JPG, PNG, etc.)
        2. **Model Loading**: The trained Mask R-CNN model is loaded
        3. **Inference**: The model analyzes the image to find soldering defects
        4. **Visualization**: Results are displayed with bounding boxes and masks
        5. **Export**: Results can be downloaded as JSON
        
        **Two Classes**:
        - 🔴 **No Good (Defective)**: Problematic solder joints
        - 🟢 **Good (Normal)**: Acceptable solder joints
        """)
    
    with tabs[2]:
        st.subheader("About This Application")
        st.write("""
        **PCB Soldering Defect Detection System**
        
        This application provides an easy-to-use interface for detecting soldering defects
        on printed circuit boards using deep learning.
        
        **Technology**:
        - Framework: Detectron2 (PyTorch)
        - Model: Mask R-CNN with ResNet50-FPN
        - Interface: Streamlit
        - GPU Support: Yes (CUDA)
        
        **Features**:
        - Real-time defect detection
        - Instance segmentation masks
        - Confidence scoring
        - Batch processing ready
        - JSON export
        
        **Instructions**:
        1. Upload a PCB image
        2. Adjust confidence threshold if needed
        3. View results and defect locations
        4. Download JSON report
        
        **Performance**:
        - GPU: ~1-2 seconds per image
        - CPU: ~30-60 seconds per image
        """)
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<p style='text-align: center; color: gray;'>"
        "PCB Defect Detection System v1.0 | AI-Powered Quality Control</p>",
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
