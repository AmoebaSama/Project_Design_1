"""
Utility functions for the soldering defect detection project
"""

import os
import json
import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple
import logging

logger = logging.getLogger(__name__)


class ImageUtils:
    """Utilities for image processing"""
    
    @staticmethod
    def load_image(image_path: str) -> np.ndarray:
        """Load image from file"""
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Failed to load image: {image_path}")
        return image
    
    @staticmethod
    def save_image(image: np.ndarray, output_path: str) -> bool:
        """Save image to file"""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        return cv2.imwrite(str(output_path), image)
    
    @staticmethod
    def get_image_size(image_path: str) -> Tuple[int, int]:
        """Get image dimensions"""
        image = ImageUtils.load_image(image_path)
        return image.shape[1], image.shape[0]
    
    @staticmethod
    def resize_image(image: np.ndarray, width: int = None, 
                    height: int = None) -> np.ndarray:
        """Resize image maintaining aspect ratio"""
        if width is None and height is None:
            raise ValueError("Specify either width or height")
        
        h, w = image.shape[:2]
        
        if width is None:
            ratio = height / float(h)
            width = int(w * ratio)
        elif height is None:
            ratio = width / float(w)
            height = int(h * ratio)
        
        return cv2.resize(image, (width, height))


class AnnotationUtils:
    """Utilities for working with annotations"""
    
    @staticmethod
    def load_cvat_json(json_path: str) -> Dict:
        """Load CVAT format JSON"""
        with open(json_path, 'r') as f:
            return json.load(f)
    
    @staticmethod
    def save_json(data: Dict, output_path: str) -> bool:
        """Save data to JSON file"""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(str(output_path), 'w') as f:
            json.dump(data, f, indent=2)
        return True
    
    @staticmethod
    def validate_annotations(json_path: str, image_path: str) -> bool:
        """Validate annotation file"""
        try:
            assert os.path.exists(json_path), f"JSON file not found: {json_path}"
            assert os.path.exists(image_path), f"Image file not found: {image_path}"
            
            cvat_data = AnnotationUtils.load_cvat_json(json_path)
            assert "shapes" in cvat_data, "Missing 'shapes' key in JSON"
            
            for shape in cvat_data["shapes"]:
                assert "label" in shape, "Missing 'label' in shape"
                assert "points" in shape, "Missing 'points' in shape"
                assert len(shape["points"]) >= 3, "Polygon needs at least 3 points"
            
            return True
        except AssertionError as e:
            logger.error(f"Validation error: {e}")
            return False
    
    @staticmethod
    def get_class_distribution(annotations_dir: str) -> Dict:
        """Get distribution of classes in dataset"""
        class_counts = {"no_good": 0, "good": 0}
        
        json_files = Path(annotations_dir).glob("*.json")
        for json_file in json_files:
            data = AnnotationUtils.load_cvat_json(str(json_file))
            for shape in data.get("shapes", []):
                label = shape.get("label", "")
                if label in class_counts:
                    class_counts[label] += 1
        
        return class_counts


class DatasetUtils:
    """Utilities for dataset management"""
    
    @staticmethod
    def get_dataset_statistics(dataset_dir: str) -> Dict:
        """Get dataset statistics"""
        dataset_path = Path(dataset_dir)
        
        # Count images
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        images = []
        for ext in image_extensions:
            images.extend(dataset_path.glob(f"**/*{ext}"))
            images.extend(dataset_path.glob(f"**/*{ext.upper()}"))
        
        # Get total size
        total_size = sum(img.stat().st_size for img in images) / (1024 ** 2)  # MB
        
        # Get image sizes
        image_sizes = []
        for img_path in images[:10]:  # Sample first 10
            try:
                width, height = ImageUtils.get_image_size(str(img_path))
                image_sizes.append((width, height))
            except:
                pass
        
        avg_size = tuple(map(int, np.mean(image_sizes, axis=0))) if image_sizes else None
        
        return {
            "total_images": len(images),
            "total_size_mb": round(total_size, 2),
            "average_image_size": avg_size,
            "min_size": tuple(map(int, np.min(image_sizes, axis=0))) if image_sizes else None,
            "max_size": tuple(map(int, np.max(image_sizes, axis=0))) if image_sizes else None,
        }
    
    @staticmethod
    def create_dataset_summary(dataset_dir: str, annotations_dir: str) -> Dict:
        """Create comprehensive dataset summary"""
        summary = {
            "dataset_stats": DatasetUtils.get_dataset_statistics(dataset_dir),
            "class_distribution": AnnotationUtils.get_class_distribution(annotations_dir),
            "annotations_count": len(list(Path(annotations_dir).glob("*.json")))
        }
        return summary


class MetricsUtils:
    """Utilities for metrics calculation"""
    
    @staticmethod
    def calculate_iou(box1: List[float], box2: List[float]) -> float:
        """Calculate Intersection over Union"""
        x1_min, y1_min, x1_max, y1_max = box1
        x2_min, y2_min, x2_max, y2_max = box2
        
        # Calculate intersection
        xi_min = max(x1_min, x2_min)
        yi_min = max(y1_min, y2_min)
        xi_max = min(x1_max, x2_max)
        yi_max = min(y1_max, y2_max)
        
        if xi_max < xi_min or yi_max < yi_min:
            return 0.0
        
        intersection = (xi_max - xi_min) * (yi_max - yi_min)
        
        # Calculate union
        box1_area = (x1_max - x1_min) * (y1_max - y1_min)
        box2_area = (x2_max - x2_min) * (y2_max - y2_min)
        union = box1_area + box2_area - intersection
        
        return intersection / union if union > 0 else 0.0
    
    @staticmethod
    def precision_recall(tp: int, fp: int, fn: int) -> Dict[str, float]:
        """Calculate precision and recall"""
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return {
            "precision": precision,
            "recall": recall,
            "f1": f1
        }


def setup_logging(log_file: str = None, level=logging.INFO):
    """Setup logging configuration"""
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    
    # File handler
    handlers = [console_handler]
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        handlers.append(file_handler)
    
    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    for handler in handlers:
        root_logger.addHandler(handler)


if __name__ == "__main__":
    # Example usage
    setup_logging()
    
    project_root = Path(__file__).parent.parent
    labeled_dir = project_root / "Labeled"
    
    # Get dataset summary
    if labeled_dir.exists():
        summary = DatasetUtils.create_dataset_summary(
            str(labeled_dir), 
            str(labeled_dir)
        )
        print("Dataset Summary:")
        print(json.dumps(summary, indent=2))
