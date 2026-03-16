"""
Data Preparation Script
Converts CVAT JSON annotations to COCO format for Mask R-CNN training
"""

import json
import os
import glob
from pathlib import Path
from PIL import Image
import numpy as np
from skimage import measure
import cv2

import argparse


class CVATToCOCOConverter:
    """
    Converts CVAT-format (labelImg JSON) annotations to COCO format
    Supports polygon annotations for instance segmentation
    """
    
    def __init__(self, labeled_dir, image_dir, output_dir, dataset_name="SolderingDefects"):
        self.labeled_dir = labeled_dir
        self.image_dir = image_dir
        self.output_dir = output_dir
        self.dataset_name = dataset_name
        self.project_root = Path(__file__).parent.parent
        self.coco_data = {
            "info": {
                "description": f"{dataset_name} Dataset for Soldering Defect Detection",
                "version": "1.0",
                "year": 2022
            },
            "licenses": [],
            "images": [],
            "annotations": [],
            "categories": [
                {"id": 1, "name": "no_good", "supercategory": "defect"},
                {"id": 2, "name": "good", "supercategory": "normal"}
            ]
        }
        self.image_id = 0
        self.annotation_id = 0
        
    def find_image_path(self, image_name):
        """Find image file recursively in image directory"""
        for root, dirs, files in os.walk(self.image_dir):
            if image_name in files:
                return os.path.join(root, image_name)
        return None
        
    def polygon_to_rle(self, points, height, width):
        """
        Convert polygon points to RLE mask for COCO format
        """
        try:
            polygon = np.array(points, dtype=np.int32)
            mask = np.zeros((height, width), dtype=np.uint8)
            cv2.fillPoly(mask, [polygon], 1)
            
            # Convert to RLE format
            fortran_ground_truth_binary_mask = np.asfortranarray(mask)
            rle = self._rle_encode(fortran_ground_truth_binary_mask)
            return rle
        except Exception as e:
            print(f"Error converting polygon to RLE: {e}")
            return None
    
    def _rle_encode(self, mask):
        """
        RLE encoding of binary mask
        """
        pixels = mask.flatten(order='F')
        pixels = np.concatenate(([0], pixels, [0]))
        runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
        runs[1::2] -= runs[::2]
        return ' '.join(str(x) for x in runs)
    
    def get_polygon_area(self, points):
        """Calculate polygon area using shoelace formula"""
        try:
            points = np.array(points)
            x = points[:, 0]
            y = points[:, 1]
            return 0.5 * abs(sum(x[i]*y[i+1] - x[i+1]*y[i] for i in range(-1, len(x)-1)))
        except:
            return 0
    
    def get_polygon_bbox(self, points):
        """Get bounding box from polygon"""
        points = np.array(points)
        x_min = max(0, int(np.min(points[:, 0])))
        y_min = max(0, int(np.min(points[:, 1])))
        x_max = int(np.max(points[:, 0]))
        y_max = int(np.max(points[:, 1]))
        width = max(1, x_max - x_min)
        height = max(1, y_max - y_min)
        return [x_min, y_min, width, height]
    
    def load_cvat_json(self, json_path):
        """Load CVAT format JSON annotation"""
        with open(json_path, 'r') as f:
            return json.load(f)
    
    def convert_image_annotation(self, image_path, json_path):
        """Convert single image and its annotations"""
        try:
            # Load image
            image = Image.open(image_path)
            img_width, img_height = image.size
            
            # Load annotations
            cvat_data = self.load_cvat_json(json_path)
            
            # Add image to COCO format
            self.image_id += 1
            # Store full path relative to project root
            image_info = {
                "id": self.image_id,
                "file_name": os.path.relpath(image_path, self.project_root),
                "height": img_height,
                "width": img_width
            }
            self.coco_data["images"].append(image_info)
            
            # Process annotations
            if "shapes" in cvat_data:
                for shape in cvat_data["shapes"]:
                    if shape["label"] in ["no_good", "good"]:
                        points = shape.get("points", [])
                        
                        if len(points) >= 3:  # Polygon needs at least 3 points
                            self.annotation_id += 1
                            
                            # Get category
                            category_id = 1 if shape["label"] == "no_good" else 2
                            
                            # Get bounding box
                            bbox = self.get_polygon_bbox(points)
                            
                            # Get area
                            area = self.get_polygon_area(points)
                            if area < 10:  # Skip very small annotations
                                continue
                            
                            # Create RLE mask
                            segmentation = self.polygon_to_rle(points, img_height, img_width)
                            
                            # Create annotation
                            annotation = {
                                "id": self.annotation_id,
                                "image_id": self.image_id,
                                "category_id": category_id,
                                "bbox": bbox,
                                "area": area,
                                "iscrowd": 0
                            }
                            
                            if segmentation:
                                annotation["segmentation"] = segmentation
                            
                            self.coco_data["annotations"].append(annotation)
            
            return True
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            return False
    
    def convert_dataset(self, train_split=0.8):
        """
        Convert entire dataset from CVAT to COCO format
        Splits into train and validation sets
        """
        
        # Get all JSON files from labeled directory
        json_files = sorted(glob.glob(os.path.join(self.labeled_dir, "*.json")))
        print(f"Found {len(json_files)} annotation files")
        
        # Process annotations
        for json_file in json_files:
            # Get corresponding image name
            base_name = os.path.basename(json_file).replace(".json", ".jpg")
            image_file = self.find_image_path(base_name)
            
            if image_file:
                success = self.convert_image_annotation(image_file, json_file)
                if success:
                    print(f"Processed: {os.path.basename(json_file)}")
            else:
                print(f"Image not found for: {base_name}")
        
        # Split into train and validation
        num_images = len(self.coco_data["images"])
        split_idx = int(num_images * train_split)
        
        train_data = self._create_dataset_split(
            self.coco_data["images"][:split_idx],
            self.coco_data["annotations"]
        )
        
        val_data = self._create_dataset_split(
            self.coco_data["images"][split_idx:],
            self.coco_data["annotations"]
        )
        
        # Save COCO format annotations
        os.makedirs(self.output_dir, exist_ok=True)
        
        with open(os.path.join(self.output_dir, "instances_train.json"), "w") as f:
            json.dump(train_data, f, indent=2)
        
        with open(os.path.join(self.output_dir, "instances_val.json"), "w") as f:
            json.dump(val_data, f, indent=2)
        
        print(f"\nDataset conversion complete!")
        print(f"Total images: {num_images}")
        print(f"Train images: {len(train_data['images'])}")
        print(f"Val images: {len(val_data['images'])}")
        print(f"Total annotations: {len(self.coco_data['annotations'])}")
        print(f"Output saved to: {self.output_dir}")
        
        return train_data, val_data
    
    def _create_dataset_split(self, image_ids, annotations):
        """Create a dataset split with filtered annotations"""
        image_id_set = {img["id"] for img in image_ids}
        
        filtered_annotations = [
            ann for ann in annotations if ann["image_id"] in image_id_set
        ]
        
        return {
            "info": self.coco_data["info"],
            "licenses": self.coco_data["licenses"],
            "images": image_ids,
            "annotations": filtered_annotations,
            "categories": self.coco_data["categories"]
        }


def main():
    """CLI entry point for dataset conversion."""
    parser = argparse.ArgumentParser(
        description="Convert CVAT JSON annotations into COCO format for training."
    )
    parser.add_argument(
        "--labeled", "-l",
        default="Labeled",
        help="Input directory containing COCO-style JSON annotation files."
    )
    parser.add_argument(
        "--images", "-i",
        default="Dataset",
        help="Input directory containing images (searched recursively)."
    )
    parser.add_argument(
        "--output", "-o",
        default="annotations",
        help="Output directory for COCO format annotation files."
    )
    parser.add_argument(
        "--split", "-s",
        type=float,
        default=0.8,
        help="Train/validation split ratio (default: 0.8)."
    )

    args = parser.parse_args()

    converter = CVATToCOCOConverter(args.labeled, args.images, args.output)
    converter.convert_dataset(train_split=args.split)


if __name__ == "__main__":
    main()
