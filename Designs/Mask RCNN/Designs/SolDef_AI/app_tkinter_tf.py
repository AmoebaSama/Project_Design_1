"""
PCB Defect Detector - Desktop GUI (TensorFlow Version)
Tkinter-based application for image upload and defect classification with TensorFlow
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
import json
from pathlib import Path
import threading
import os

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

try:
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False


class DefectDetectorGUI:
    """Desktop GUI for defect detection using TensorFlow"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("PCB Defect Detector (TensorFlow)")
        self.root.geometry("1400x900")
        self.root.resizable(True, True)
        
        # Style
        style = ttk.Style()
        style.theme_use("clam")
        
        self.image = None
        self.last_annotated_image = None
        self.predictions = None
        self.defects = []
        self.detector = None
        self.model = None
        self.zoom_factor = 1.0
        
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
        
        subtitle = ttk.Label(header_frame, text="TensorFlow-Powered Soldering Defect Detection",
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
        
        ttk.Label(stats_frame, text="Defective:").pack(anchor=tk.W, padx=5, pady=2)
        self.defective_label = ttk.Label(stats_frame, text="0", font=("Arial", 12, "bold"), foreground="red")
        self.defective_label.pack(anchor=tk.W, padx=15, pady=2)
        
        ttk.Label(stats_frame, text="Normal:").pack(anchor=tk.W, padx=5, pady=2)
        self.normal_label = ttk.Label(stats_frame, text="0", font=("Arial", 12, "bold"), foreground="green")
        self.normal_label.pack(anchor=tk.W, padx=15, pady=2)
        
        # System info
        ttk.Separator(left_panel, orient=tk.HORIZONTAL).pack(pady=10, fill=tk.X)
        ttk.Label(left_panel, text="System Info", font=("Arial", 10, "bold")).pack(pady=5, padx=10)
        self.device_label = ttk.Label(left_panel, text="Loading...", font=("Arial", 9))
        self.device_label.pack(anchor=tk.W, padx=10, pady=2)
        
        # Export button
        export_btn = ttk.Button(
            left_panel,
            text="💾 Export Results (JSON)",
            command=self.export_results
        )
        export_btn.pack(pady=10, padx=10, fill=tk.X)
        
        # Center - Original and Annotated Images
        image_frame = ttk.Frame(main_frame)
        image_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
        
        # Original image
        ttk.Label(image_frame, text="Original Image", font=("Arial", 10, "bold")).pack(anchor=tk.W, pady=5)
        self.original_canvas = tk.Canvas(image_frame, bg="gray", height=350)
        self.original_canvas.pack(fill=tk.BOTH, expand=True, pady=5)
        
        # Annotated image
        ttk.Label(image_frame, text="Annotated Result", font=("Arial", 10, "bold")).pack(anchor=tk.W, pady=5)
        
        # Zoom controls for annotated image
        zoom_frame = ttk.Frame(image_frame)
        zoom_frame.pack(fill=tk.X, pady=(0, 10))
        ttk.Label(zoom_frame, text="Zoom:").pack(side=tk.LEFT, padx=(0, 5))
        self.zoom_var = tk.DoubleVar(value=1.0)
        zoom_slider = ttk.Scale(
            zoom_frame,
            from_=0.5,
            to=3.0,
            orient=tk.HORIZONTAL,
            variable=self.zoom_var,
            command=self.update_zoom
        )
        zoom_slider.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.zoom_label = ttk.Label(zoom_frame, text="100%")
        self.zoom_label.pack(side=tk.LEFT, padx=(5, 0))
        
        # Scrollable canvas for annotated image (zoomable)
        result_frame = ttk.Frame(image_frame)
        result_frame.pack(fill=tk.BOTH, expand=True, pady=5)

        self.result_canvas = tk.Canvas(result_frame, bg="gray")
        self.result_canvas.grid(row=0, column=0, sticky="nsew")

        self.result_vscroll = ttk.Scrollbar(result_frame, orient=tk.VERTICAL, command=self.result_canvas.yview)
        self.result_vscroll.grid(row=0, column=1, sticky="ns")
        self.result_hscroll = ttk.Scrollbar(result_frame, orient=tk.HORIZONTAL, command=self.result_canvas.xview)
        self.result_hscroll.grid(row=1, column=0, sticky="ew")

        self.result_canvas.configure(yscrollcommand=self.result_vscroll.set, xscrollcommand=self.result_hscroll.set)
        result_frame.rowconfigure(0, weight=1)
        result_frame.columnconfigure(0, weight=1)

        # Right panel - Defect list
        right_panel = ttk.LabelFrame(main_frame, text="Detected Defects", width=300)
        right_panel.pack(side=tk.LEFT, fill=tk.BOTH, padx=5)
        right_panel.pack_propagate(False)
        
        # Treeview for defects
        columns = ("ID", "Class", "Conf", "Area (px²)")
        self.defect_tree = ttk.Treeview(right_panel, columns=columns, height=20)
        self.defect_tree.column("#0", width=0, stretch=tk.NO)
        self.defect_tree.column("ID", anchor=tk.W, width=40)
        self.defect_tree.column("Class", anchor=tk.W, width=80)
        self.defect_tree.column("Conf", anchor=tk.W, width=60)
        self.defect_tree.column("Area (px²)", anchor=tk.W, width=90)
        
        self.defect_tree.heading("#0", text="", anchor=tk.W)
        self.defect_tree.heading("ID", text="ID", anchor=tk.W)
        self.defect_tree.heading("Class", text="Class", anchor=tk.W)
        self.defect_tree.heading("Conf", text="Conf", anchor=tk.W)
        self.defect_tree.heading("Area (px²)", text="Area", anchor=tk.W)
        
        self.defect_tree.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Status bar
        self.status_var = tk.StringVar(value="Ready")
        status_bar = ttk.Label(self.root, textvariable=self.status_var, relief=tk.SUNKEN)
        status_bar.pack(side=tk.BOTTOM, fill=tk.X, padx=5, pady=5)
    
    def check_gpu(self):
        """Check GPU availability"""
        if not TF_AVAILABLE:
            self.device_label.config(text="TensorFlow not installed - CPU mode", foreground="red")
            return
        
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            self.device_label.config(
                text=f"GPU: {len(gpus)} GPU(s) available",
                foreground="green"
            )
        else:
            self.device_label.config(text="CPU (GPU not available)", foreground="orange")
    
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
            try:
                self.image = cv2.imread(file_path)
                if self.image is None:
                    messagebox.showerror("Error", "Could not load image")
                    return
                
                # Display original image (fit to canvas)
                self.display_image(self.image, self.original_canvas, photo_attr="original_photo", fit_to_canvas=True)
                self.status_var.set(f"Image loaded: {Path(file_path).name}")
                self.defects = []
                self.update_defect_list()
                
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load image: {str(e)}")
    
    def display_image(self, cv_image, canvas, photo_attr="photo", fit_to_canvas=False):
        """Display image on canvas.

        `fit_to_canvas` controls whether the image is scaled down to fit the canvas.
        For zoomable annotations, set this to False and allow scrolling instead.
        """
        img_rgb = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)

        if fit_to_canvas:
            # Ensure canvas has been rendered so we can get correct dimensions
            canvas.update_idletasks()
            canvas_w = canvas.winfo_width()
            canvas_h = canvas.winfo_height()
            if canvas_w > 1 and canvas_h > 1:
                img_pil.thumbnail((canvas_w, canvas_h), Image.Resampling.LANCZOS)

        # Keep a reference on the instance to prevent garbage collection
        photo = ImageTk.PhotoImage(img_pil)
        setattr(self, photo_attr, photo)

        canvas.delete("all")

        # Center image if it is smaller than canvas
        canvas.update_idletasks()
        canvas_w = canvas.winfo_width()
        canvas_h = canvas.winfo_height()
        x = max(0, (canvas_w - img_pil.width) // 2)
        y = max(0, (canvas_h - img_pil.height) // 2)

        canvas.create_image(x, y, image=photo, anchor="nw")

        # If this is the result canvas, set scroll region to the full image area
        if canvas == self.result_canvas:
            canvas.config(scrollregion=(0, 0, img_pil.width, img_pil.height))
    
    def run_inference(self):
        """Run inference in separate thread"""
        if self.image is None:
            messagebox.showwarning("Warning", "Please upload an image first")
            return
        
        self.status_var.set("Running inference...")
        self.root.update()
        
        thread = threading.Thread(target=self._inference_thread)
        thread.daemon = True
        thread.start()
    
    def _inference_thread(self):
        """Inference thread using trained TensorFlow model"""
        try:
            if not TF_AVAILABLE:
                messagebox.showerror("Error", "TensorFlow not installed")
                return

            # Load the trained model if not already loaded
            if self.model is None:
                model_path = Path("models/efficient_model.keras")
                if model_path.exists():
                    self.model = tf.keras.models.load_model(str(model_path))
                    print("✓ Trained model loaded successfully")
                else:
                    messagebox.showerror("Error", "Trained model not found. Please run training first.")
                    return

            # Preprocess image for the model
            img_resized = cv2.resize(self.image, (224, 224))
            img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
            img_normalized = img_rgb.astype(np.float32) / 255.0
            img_batch = np.expand_dims(img_normalized, axis=0)

            # Get prediction
            predictions = self.model.predict(img_batch, verbose=0)
            pred_class = np.argmax(predictions[0])
            confidence = float(predictions[0][pred_class])

            # Class names
            class_names = ["No Good (Defective)", "Good (Normal)"]
            class_type = "defective" if pred_class == 0 else "good"

            # Create defect entry (even for "good" images, show the classification)
            self.defects = [{
                "id": 0,
                "class": class_names[pred_class],
                "class_type": class_type,
                "confidence": confidence,
                "bbox": [0, 0, self.image.shape[1], self.image.shape[0]],  # Full image
                "area": float(self.image.shape[0] * self.image.shape[1]),
                "contour": None
            }]

            # Display results
            self.display_results()
            status_msg = f"Classification: {class_names[pred_class]} ({confidence:.1%} confidence)"
            self.status_var.set(status_msg)

        except Exception as e:
            messagebox.showerror("Error", f"Inference failed: {str(e)}")
            import traceback
            traceback.print_exc()
            self.status_var.set("Error during inference")
    
    def display_results(self):
        """Display inference results"""
        defective_count = sum(1 for d in self.defects if d["class_type"] == "defective")
        good_count = sum(1 for d in self.defects if d["class_type"] == "good")
        
        # Update statistics
        self.total_label.config(text=str(len(self.defects)))
        self.defective_label.config(text=str(defective_count))
        self.normal_label.config(text=str(good_count))
        
        # Create annotated image
        annotated = self.image.copy()
        colors = {
            "defective": (0, 0, 255),  # Red
            "good": (0, 255, 0)        # Green
        }
        
        for defect in self.defects:
            x1, y1, x2, y2 = [int(v) for v in defect["bbox"]]
            color = colors[defect["class_type"]]
            
            # Draw bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            label = f"{defect['class']}: {defect['confidence']:.1%}"
            cv2.putText(annotated, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Store annotated image for zooming
        self.last_annotated_image = annotated.copy()

        # Prepare base zoom image (fit to canvas)
        # This ensures initial view is fully visible and only zoom changes it
        self.base_zoom_image = self._get_fit_image(annotated, self.result_canvas)
        self.zoom_var.set(1.0)
        self.zoom_label.config(text="100%")

        # Display annotated image at default zoom (fit-to-canvas)
        self.display_image(self.base_zoom_image, self.result_canvas, photo_attr="result_photo")

        # Update defect list
        self.update_defect_list()
    def update_defect_list(self):
        """Update defect treeview"""
        # Clear existing items
        for item in self.defect_tree.get_children():
            self.defect_tree.delete(item)
        
        # Add defects
        for defect in self.defects:
            values = (
                str(defect["id"]),
                defect["class"],
                f"{defect['confidence']:.1%}",
                f"{defect['area']:.0f}"
            )
            tag = "defective" if defect["class_type"] == "defective" else "good"
            self.defect_tree.insert("", "end", values=values, tags=(tag,))
        
        # Configure tag colors
        self.defect_tree.tag_configure("defective", foreground="red")
        self.defect_tree.tag_configure("good", foreground="green")
    
    def _get_fit_image(self, image, canvas):
        """Return a copy of the image scaled to fit inside the canvas."""
        canvas.update_idletasks()
        canvas_w = canvas.winfo_width()
        canvas_h = canvas.winfo_height()
        if canvas_w <= 1 or canvas_h <= 1:
            return image
        
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)
        img_pil.thumbnail((canvas_w, canvas_h), Image.Resampling.LANCZOS)
        return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

    def update_zoom(self, value):
        """Update the zoom factor and redraw annotated image"""
        try:
            self.zoom_factor = float(value)
        except Exception:
            self.zoom_factor = 1.0
        self.zoom_label.config(text=f"{int(self.zoom_factor * 100)}%")

        if hasattr(self, "base_zoom_image") and self.base_zoom_image is not None:
            if self.zoom_factor == 1.0:
                # Fit-to-canvas view (already computed)
                self.display_image(self.base_zoom_image, self.result_canvas, photo_attr="result_photo")
            else:
                # Zoom relative to full-resolution annotated image
                full = self.last_annotated_image
                h, w = full.shape[:2]
                target_w = max(1, int(w * self.zoom_factor))
                target_h = max(1, int(h * self.zoom_factor))
                # Use nearest neighbor to keep labels sharp when zooming in
                zoomed = cv2.resize(full, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
                self.display_image(zoomed, self.result_canvas, photo_attr="result_photo")

    def export_results(self):
        """Export results to JSON"""
        if not self.defects:
            messagebox.showwarning("Warning", "No defects detected yet")
            return
        
        file_path = filedialog.asksaveasfilename(
            defaultextension=".json",
            filetypes=[("JSON Files", "*.json"), ("All Files", "*.*")]
        )
        
        if file_path:
            try:
                results = {
                    "total_detections": len(self.defects),
                    "defective_count": sum(1 for d in self.defects if d["class_type"] == "defective"),
                    "normal_count": sum(1 for d in self.defects if d["class_type"] == "good"),
                    "confidence_threshold": self.confidence_var.get(),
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
                
                messagebox.showinfo("Success", f"Results exported to:\n{file_path}")
                self.status_var.set(f"Exported: {Path(file_path).name}")
                
            except Exception as e:
                messagebox.showerror("Error", f"Failed to export: {str(e)}")


def main():
    """Main application"""
    root = tk.Tk()
    app = DefectDetectorGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
