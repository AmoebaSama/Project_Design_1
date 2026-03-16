"""
PCB Defect Detector - Desktop GUI
Tkinter-based application for image upload and defect classification
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
import json
from pathlib import Path
import threading

# Try importing torch, but don't fail if missing
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

class DefectDetectorGUI:
    """Desktop GUI for defect detection"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("PCB Defect Detector")
        self.root.geometry("1400x900")
        self.root.resizable(True, True)
        
        # Style
        style = ttk.Style()
        style.theme_use("clam")
        
        self.image = None
        self.predictions = None
        self.defects = []
        self.detector = None
        
        self.setup_ui()
        self.check_gpu()
    
    def setup_ui(self):
        """Setup user interface"""
        
        # Header
        header_frame = ttk.Frame(self.root)
        header_frame.pack(fill=tk.X, padx=10, pady=10)
        
        title = ttk.Label(header_frame, text="🔍 PCB Defect Detector", 
                         font=("Arial", 20, "bold"))
        title.pack(side=tk.LEFT)
        
        subtitle = ttk.Label(header_frame, text="AI-Powered Soldering Defect Detection",
                            font=("Arial", 10), foreground="gray")
        subtitle.pack(side=tk.LEFT, padx=20)
        
        # Main content frame
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Left panel - Upload and controls
        left_panel = ttk.LabelFrame(main_frame, text="Upload & Settings", width=250)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, padx=5)
        left_panel.pack_propagate(False)
        
        # Upload button
        upload_btn = ttk.Button(
            left_panel,
            text="📤 Upload Image",
            command=self.upload_image
        )
        upload_btn.pack(pady=10, padx=10, fill=tk.X)
        
        # Confidence threshold
        ttk.Label(left_panel, text="Confidence Threshold:").pack(pady=(10, 0), padx=10)
        self.confidence_var = tk.DoubleVar(value=0.5)
        confidence_scale = ttk.Scale(
            left_panel,
            from_=0.0,
            to=1.0,
            orient=tk.HORIZONTAL,
            variable=self.confidence_var
        )
        confidence_scale.pack(pady=5, padx=10, fill=tk.X)
        
        self.confidence_label = ttk.Label(left_panel, text="0.50")
        self.confidence_label.pack(padx=10)
        confidence_scale.config(command=self.update_confidence_label)
        
        # Run inference button
        inference_btn = ttk.Button(
            left_panel,
            text="🚀 Run Inference",
            command=self.run_inference
        )
        inference_btn.pack(pady=10, padx=10, fill=tk.X)
        
        # Statistics frame
        ttk.Separator(left_panel, orient=tk.HORIZONTAL).pack(pady=10, fill=tk.X)
        stats_frame = ttk.LabelFrame(left_panel, text="Statistics")
        stats_frame.pack(pady=10, padx=10, fill=tk.X)
        
        ttk.Label(stats_frame, text="Total Detections:").pack(anchor=tk.W, padx=5, pady=2)
        self.total_label = ttk.Label(stats_frame, text="0", font=("Arial", 12, "bold"))
        self.total_label.pack(anchor=tk.W, padx=15, pady=2)
        
        ttk.Label(stats_frame, text="🔴 Defective:").pack(anchor=tk.W, padx=5, pady=2)
        self.defective_label = ttk.Label(stats_frame, text="0", foreground="red", 
                                         font=("Arial", 12, "bold"))
        self.defective_label.pack(anchor=tk.W, padx=15, pady=2)
        
        ttk.Label(stats_frame, text="🟢 Normal:").pack(anchor=tk.W, padx=5, pady=2)
        self.normal_label = ttk.Label(stats_frame, text="0", foreground="green",
                                      font=("Arial", 12, "bold"))
        self.normal_label.pack(anchor=tk.W, padx=15, pady=2)
        
        # Device info
        ttk.Separator(left_panel, orient=tk.HORIZONTAL).pack(pady=10, fill=tk.X)
        device_frame = ttk.LabelFrame(left_panel, text="System Info")
        device_frame.pack(pady=10, padx=10, fill=tk.X)
        
        self.device_label = ttk.Label(device_frame, text="CPU", font=("Arial", 10))
        self.device_label.pack(anchor=tk.W, padx=5, pady=5)
        
        # Export button
        export_btn = ttk.Button(
            left_panel,
            text="💾 Export Results (JSON)",
            command=self.export_results
        )
        export_btn.pack(pady=10, padx=10, fill=tk.X)
        
        # Center panel - Images
        center_panel = ttk.Frame(main_frame)
        center_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
        
        # Original image
        orig_frame = ttk.LabelFrame(center_panel, text="Original Image")
        orig_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
        
        self.original_label = ttk.Label(orig_frame, text="No image loaded",
                                       foreground="gray")
        self.original_label.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Annotated image
        annot_frame = ttk.LabelFrame(center_panel, text="Annotated Result")
        annot_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
        
        self.annotated_label = ttk.Label(annot_frame, text="No predictions yet",
                                        foreground="gray")
        self.annotated_label.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Right panel - Defect list
        right_panel = ttk.LabelFrame(main_frame, text="Detected Defects", width=300)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, padx=5)
        right_panel.pack_propagate(False)
        
        # Treeview for defects
        columns = ("ID", "Class", "Confidence", "Area")
        self.tree = ttk.Treeview(right_panel, columns=columns, height=20)
        self.tree.column("#0", width=0, stretch=tk.NO)
        self.tree.column("ID", width=30)
        self.tree.column("Class", width=100)
        self.tree.column("Confidence", width=80)
        self.tree.column("Area", width=80)
        
        self.tree.heading("#0", text="", anchor=tk.W)
        self.tree.heading("ID", text="ID", anchor=tk.W)
        self.tree.heading("Class", text="Class", anchor=tk.W)
        self.tree.heading("Confidence", text="Conf", anchor=tk.W)
        self.tree.heading("Area", text="Area (px²)", anchor=tk.W)
        
        self.tree.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Status bar
        self.status_var = tk.StringVar(value="Ready")
        status_bar = ttk.Label(self.root, textvariable=self.status_var, 
                              relief=tk.SUNKEN, anchor=tk.W)
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)
    
    def check_gpu(self):
        """Check GPU availability"""
        if TORCH_AVAILABLE and torch.cuda.is_available():
            self.device_label.config(
                text=f"GPU: {torch.cuda.get_device_name(0)}",
                foreground="green"
            )
        elif TORCH_AVAILABLE:
            self.device_label.config(text="CPU (GPU not available)", foreground="orange")
        else:
            self.device_label.config(text="PyTorch not installed - CPU mode", foreground="red")
    
    def update_confidence_label(self, value):
        """Update confidence label"""
        self.confidence_label.config(text=f"{float(value):.2f}")
    
    def upload_image(self):
        """Upload image file"""
        file_path = filedialog.askopenfilename(
            title="Select PCB Image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp"), ("All Files", "*.*")]
        )
        
        if file_path:
            self.image = cv2.imread(file_path)
            if self.image is None:
                messagebox.showerror("Error", "Failed to load image")
                return
            
            self.display_original_image()
            self.status_var.set(f"Image loaded: {Path(file_path).name}")
    
    def display_original_image(self):
        """Display original image in UI"""
        if self.image is None:
            return
        
        # Resize for display
        h, w = self.image.shape[:2]
        max_size = 300
        scale = min(max_size / h, max_size / w)
        
        if scale < 1:
            new_w = int(w * scale)
            new_h = int(h * scale)
            display_image = cv2.resize(self.image, (new_w, new_h))
        else:
            display_image = self.image.copy()
        
        # Convert to PIL
        display_image_rgb = cv2.cvtColor(display_image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(display_image_rgb)
        
        # Display
        photo = ImageTk.PhotoImage(pil_image)
        self.original_label.config(image=photo, text="")
        self.original_label.image = photo
    
    def run_inference(self):
        """Run inference in separate thread"""
        if self.image is None:
            messagebox.showwarning("Warning", "Please upload an image first")
            return
        
        # Disable button
        self.status_var.set("Running inference...")
        self.root.update()
        
        # Run in thread
        thread = threading.Thread(target=self._inference_thread)
        thread.daemon = True
        thread.start()
    
    def _inference_thread(self):
        """Inference thread"""
        try:
            # Try to use Detectron2 if available
            try:
                from detectron2.config import get_cfg
                from detectron2.engine import DefaultPredictor
                from detectron2 import model_zoo
                
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                
                # Load model
                cfg = get_cfg()
                cfg.merge_from_file(
                    model_zoo.get_config_file(
                        "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
                    )
                )
                
                model_path = Path("models/model_final.pth")
                if model_path.exists():
                    cfg.MODEL.WEIGHTS = str(model_path)
                else:
                    cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(
                        "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
                    )
                
                cfg.MODEL.ROI_HEADS.NUM_CLASSES = 2
                cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = self.confidence_var.get()
                cfg.MODEL.DEVICE = str(device)
                
                # Run prediction
                predictor = DefaultPredictor(cfg)
                predictions = predictor(self.image)
                
                # Extract defects
                self.defects = self._extract_defects(predictions)
                
            except (ImportError, ModuleNotFoundError) as e:
                # Fallback: Use basic image processing for demo
                messagebox.showwarning(
                    "Detectron2 Not Installed",
                    "Detectron2 is not installed. Using demo mode with basic edge detection.\n\n" +
                    "To use the full Mask R-CNN model, please run:\n" +
                    "pip install detectron2"
                )
                self._demo_inference()
                return
            
            # Display results
            self.display_results()
            self.status_var.set(f"Inference complete: {len(self.defects)} defects detected")
            
        except Exception as e:
            messagebox.showerror("Error", f"Inference failed: {str(e)}")
            self.status_var.set("Error during inference")
    
    def _demo_inference(self):
        """Demo inference using basic image processing"""
        # Simple edge detection as demo
        gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)
        
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Create demo defects from contours
        self.defects = []
        for i, contour in enumerate(contours[:10]):  # Limit to 10 for demo
            x, y, w, h = cv2.boundingRect(contour)
            if w * h > 100:  # Minimum size
                defect = {
                    "id": i,
                    "class": "Demo Detection",
                    "class_type": "demo",
                    "confidence": 0.75,
                    "bbox": [float(x), float(y), float(x + w), float(y + h)],
                    "area": float(w * h),
                    "mask": np.zeros((self.image.shape[0], self.image.shape[1]))
                }
                self.defects.append(defect)
    
    def _extract_defects(self, predictions):
        """Extract defect information"""
        instances = predictions["instances"].to("cpu")
        defects = []
        
        for i in range(len(instances)):
            score = instances.scores[i].item()
            class_id = instances.pred_classes[i].item()
            
            if score >= self.confidence_var.get():
                bbox = instances.pred_boxes[i].tensor.numpy()[0]
                mask = instances.pred_masks[i].numpy()
                
                defect = {
                    "id": i,
                    "class": "No Good" if class_id == 0 else "Good",
                    "class_type": "defective" if class_id == 0 else "good",
                    "confidence": float(score),
                    "bbox": [float(x) for x in bbox],
                    "area": float(mask.sum()),
                    "mask": mask
                }
                defects.append(defect)
        
        return defects
    
    def display_results(self):
        """Display inference results"""
        # Update statistics
        defective_count = sum(1 for d in self.defects if d["class_type"] == "defective")
        good_count = sum(1 for d in self.defects if d["class_type"] == "good")
        
        self.total_label.config(text=str(len(self.defects)))
        self.defective_label.config(text=str(defective_count))
        self.normal_label.config(text=str(good_count))
        
        # Update tree view
        self.tree.delete(*self.tree.get_children())
        for idx, defect in enumerate(self.defects, 1):
            self.tree.insert("", "end",
                           values=(defect["id"], defect["class"],
                                 f"{defect['confidence']:.2%}",
                                 f"{defect['area']:.0f}"))
        
        # Create annotated image
        vis_image = self.image.copy()
        colors = {
            "defective": (0, 0, 255),  # Red
            "good": (0, 255, 0)        # Green
        }
        
        for defect in self.defects:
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
            
            # Add label
            label = f"{defect['class']}: {defect['confidence']:.2%}"
            cv2.putText(vis_image, label, (x1, y1 - 10),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Display annotated image
        h, w = vis_image.shape[:2]
        max_size = 300
        scale = min(max_size / h, max_size / w)
        
        if scale < 1:
            new_w = int(w * scale)
            new_h = int(h * scale)
            display_image = cv2.resize(vis_image, (new_w, new_h))
        else:
            display_image = vis_image.copy()
        
        display_image_rgb = cv2.cvtColor(display_image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(display_image_rgb)
        
        photo = ImageTk.PhotoImage(pil_image)
        self.annotated_label.config(image=photo, text="")
        self.annotated_label.image = photo
    
    def export_results(self):
        """Export results to JSON"""
        if not self.defects:
            messagebox.showwarning("Warning", "No detections to export")
            return
        
        file_path = filedialog.asksaveasfilename(
            defaultextension=".json",
            filetypes=[("JSON Files", "*.json"), ("All Files", "*.*")]
        )
        
        if file_path:
            results = {
                "total_detections": len(self.defects),
                "defective_count": sum(1 for d in self.defects 
                                      if d["class_type"] == "defective"),
                "good_count": sum(1 for d in self.defects 
                                 if d["class_type"] == "good"),
                "defects": [
                    {
                        "id": d["id"],
                        "class": d["class"],
                        "confidence": d["confidence"],
                        "bbox": d["bbox"],
                        "area": d["area"]
                    }
                    for d in self.defects
                ]
            }
            
            with open(file_path, 'w') as f:
                json.dump(results, f, indent=2)
            
            messagebox.showinfo("Success", f"Results exported to {file_path}")
            self.status_var.set(f"Results exported: {Path(file_path).name}")


def main():
    """Main function"""
    root = tk.Tk()
    app = DefectDetectorGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
