"""
Inference and Evaluation Script
Perform predictions on test images and visualize results
"""

import os
import cv2
import numpy as np
import torch
from pathlib import Path
import json
from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor
from detectron2.data import MetadataCatalog
from detectron2.utils.visualizer import Visualizer, ColorMode
from detectron2 import model_zoo
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SolderingDefectInference:
    """
    Performs inference on images using trained Mask R-CNN model
    """
    
    def __init__(self, model_weights_path=None, config_file_path=None):
        """
        Initialize inference module
        
        Args:
            model_weights_path: Path to trained model weights
            config_file_path: Path to config file
        """
        self.project_root = Path(__file__).parent.parent
        self.output_dir = self.project_root / "output"
        self.models_dir = self.project_root / "models"
        
        # Setup configuration
        self.cfg = get_cfg()
        self.cfg.merge_from_file(
            model_zoo.get_config_file(
                "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
            )
        )
        
        # Load model weights
        if model_weights_path and os.path.exists(model_weights_path):
            self.cfg.MODEL.WEIGHTS = model_weights_path
            logger.info(f"Loaded model weights from: {model_weights_path}")
        else:
            # Try to find model in output directory
            model_path = self.output_dir / "model_final.pth"
            if model_path.exists():
                self.cfg.MODEL.WEIGHTS = str(model_path)
                logger.info(f"Found model at: {model_path}")
            else:
                logger.warning("No trained model found, using COCO pretrained weights")
                self.cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(
                    "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
                )
        
        # Model configuration
        self.cfg.MODEL.ROI_HEADS.NUM_CLASSES = 2  # no_good, good
        self.cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
        self.cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Create predictor
        self.predictor = DefaultPredictor(self.cfg)
        
        # Setup metadata
        self.metadata = MetadataCatalog.get("soldering_defect_train")
        self.metadata.thing_classes = ["no_good", "good"]
        self.metadata.thing_colors = [(255, 0, 0), (0, 255, 0)]
    
    def predict(self, image_path):
        """
        Predict on a single image
        
        Args:
            image_path: Path to input image
            
        Returns:
            predictions: Model predictions (instances)
            image: Original image
        """
        
        image = cv2.imread(str(image_path))
        if image is None:
            logger.error(f"Failed to load image: {image_path}")
            return None, None
        
        logger.info(f"Running prediction on: {image_path}")
        
        # Make prediction
        predictions = self.predictor(image)
        
        return predictions, image
    
    def visualize_predictions(self, image, predictions, output_path=None):
        """
        Visualize predictions on image
        
        Args:
            image: Input image
            predictions: Model predictions
            output_path: Path to save visualization
            
        Returns:
            vis_image: Visualized image
        """
        
        # Create visualizer
        visualizer = Visualizer(
            image[:, :, ::-1],  # Convert BGR to RGB
            metadata=self.metadata,
            instance_mode=ColorMode.IMAGE_BW
        )
        
        # Draw predictions
        instances = predictions["instances"].to("cpu")
        vis_output = visualizer.draw_instance_predictions(instances)
        
        # Save visualization
        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            vis_image = vis_output.get_image()
            cv2.imwrite(str(output_path), vis_image[:, :, ::-1])  # Convert RGB back to BGR
            logger.info(f"Saved visualization to: {output_path}")
        
        return vis_output
    
    def extract_defects(self, predictions, confidence_threshold=0.5):
        """
        Extract detected defects from predictions
        
        Args:
            predictions: Model predictions
            confidence_threshold: Minimum confidence score
            
        Returns:
            defects: List of detected defects
        """
        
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
                    "class": "no_good" if class_id == 0 else "good",
                    "confidence": float(score),
                    "bbox": [float(x) for x in bbox],
                    "area": float(mask.sum())
                }
                
                defects.append(defect)
        
        return defects
    
    def process_directory(self, input_dir, output_visualization_dir=None, 
                         output_json_dir=None):
        """
        Process all images in a directory
        
        Args:
            input_dir: Directory containing images to process
            output_visualization_dir: Directory to save visualizations
            output_json_dir: Directory to save detection results as JSON
        """
        
        input_dir = Path(input_dir)
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_files = []
        
        for ext in image_extensions:
            image_files.extend(input_dir.glob(f"*{ext}"))
            image_files.extend(input_dir.glob(f"*{ext.upper()}"))
        
        logger.info(f"Found {len(image_files)} images in {input_dir}")
        
        results = []
        
        for image_path in image_files:
            try:
                # Run inference
                predictions, image = self.predict(str(image_path))
                
                if predictions is None:
                    continue
                
                # Extract defects
                defects = self.extract_defects(predictions, confidence_threshold=0.5)
                
                # Visualize
                if output_visualization_dir:
                    vis_output_path = Path(output_visualization_dir) / f"vis_{image_path.name}"
                    self.visualize_predictions(image, predictions, str(vis_output_path))
                
                # Save JSON results
                if output_json_dir:
                    json_output_path = Path(output_json_dir) / f"{image_path.stem}.json"
                    json_output_path.parent.mkdir(parents=True, exist_ok=True)
                    
                    result = {
                        "image": image_path.name,
                        "num_defects": len(defects),
                        "defects": defects
                    }
                    
                    with open(str(json_output_path), 'w') as f:
                        json.dump(result, f, indent=2)
                
                results.append({
                    "image": image_path.name,
                    "num_defects": len(defects),
                    "summary": f"Found {len(defects)} defects"
                })
                
                logger.info(f"Processed: {image_path.name} - Found {len(defects)} defects")
            
            except Exception as e:
                logger.error(f"Error processing {image_path}: {e}")
        
        return results
    
    def analyze_defects(self, predictions):
        """
        Analyze detected defects statistics
        
        Args:
            predictions: Model predictions
            
        Returns:
            analysis: Dictionary containing analysis results
        """
        
        instances = predictions["instances"].to("cpu")
        
        defects = self.extract_defects(predictions, confidence_threshold=0.0)
        
        no_good_count = sum(1 for d in defects if d["class"] == "no_good")
        good_count = sum(1 for d in defects if d["class"] == "good")
        
        analysis = {
            "total_instances": len(defects),
            "no_good_count": no_good_count,
            "good_count": good_count,
            "average_confidence": float(np.mean([d["confidence"] for d in defects])) if defects else 0,
            "min_confidence": float(np.min([d["confidence"] for d in defects])) if defects else 0,
            "max_confidence": float(np.max([d["confidence"] for d in defects])) if defects else 0,
        }
        
        return analysis


def main():
    """Main inference function"""
    
    # Initialize inference
    inference = SolderingDefectInference()
    
    # Process test images
    test_dir = Path(__file__).parent.parent / "Labeled"
    output_vis_dir = Path(__file__).parent.parent / "output" / "visualizations"
    output_json_dir = Path(__file__).parent.parent / "output" / "predictions"
    
    # Process first 10 images for demonstration
    results = inference.process_directory(
        test_dir,
        output_visualization_dir=output_vis_dir,
        output_json_dir=output_json_dir
    )
    
    logger.info(f"\nProcessing complete! Processed {len(results)} images")
    logger.info(f"Visualizations saved to: {output_vis_dir}")
    logger.info(f"Predictions saved to: {output_json_dir}")


if __name__ == "__main__":
    main()
