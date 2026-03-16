"""
Dataset Analysis and Visualization Script
Analyze and visualize the soldering defect dataset
"""

import os
import json
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict
import argparse
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DatasetAnalyzer:
    """Analyze and visualize dataset"""
    
    def __init__(self, labeled_dir):
        self.labeled_dir = Path(labeled_dir)
        self.images = sorted(self.labeled_dir.glob("*.jpg"))
        self.annotations = sorted(self.labeled_dir.glob("*.json"))
        
    def analyze_annotations(self):
        """Analyze annotation statistics"""
        stats = {
            "total_images": 0,
            "total_annotations": 0,
            "class_distribution": defaultdict(int),
            "annotations_per_image": [],
            "image_sizes": [],
            "polygon_sizes": []
        }
        
        for json_file in self.annotations:
            image_file = json_file.with_suffix(".jpg")
            
            if not image_file.exists():
                continue
            
            # Load annotation
            with open(json_file, 'r') as f:
                data = json.load(f)
            
            # Load image
            image = cv2.imread(str(image_file))
            if image is None:
                continue
            
            stats["total_images"] += 1
            h, w = image.shape[:2]
            stats["image_sizes"].append((w, h))
            
            annotations_count = 0
            for shape in data.get("shapes", []):
                label = shape.get("label", "")
                if label in ["no_good", "good"]:
                    stats["total_annotations"] += 1
                    annotations_count += 1
                    stats["class_distribution"][label] += 1
                    
                    # Calculate polygon area
                    points = np.array(shape.get("points", []))
                    if len(points) >= 3:
                        x = points[:, 0]
                        y = points[:, 1]
                        area = 0.5 * abs(sum(x[i]*y[i+1] - x[i+1]*y[i] 
                                            for i in range(-1, len(x)-1)))
                        stats["polygon_sizes"].append(area)
            
            stats["annotations_per_image"].append(annotations_count)
        
        return stats
    
    def print_statistics(self, stats):
        """Print statistics"""
        print("\n" + "=" * 70)
        print(" DATASET STATISTICS ".center(70))
        print("=" * 70)
        
        print(f"\nImage Statistics:")
        print(f"  Total images: {stats['total_images']}")
        print(f"  Total annotations: {stats['total_annotations']}")
        
        if stats['annotations_per_image']:
            avg_annotations = np.mean(stats['annotations_per_image'])
            print(f"  Average annotations per image: {avg_annotations:.2f}")
            print(f"  Min annotations: {min(stats['annotations_per_image'])}")
            print(f"  Max annotations: {max(stats['annotations_per_image'])}")
        
        print(f"\nClass Distribution:")
        for class_name, count in stats['class_distribution'].items():
            percentage = (count / stats['total_annotations'] * 100) if stats['total_annotations'] > 0 else 0
            print(f"  {class_name}: {count} ({percentage:.1f}%)")
        
        if stats['image_sizes']:
            sizes = np.array(stats['image_sizes'])
            print(f"\nImage Sizes:")
            print(f"  Average: {int(sizes.mean(axis=0)[0])} x {int(sizes.mean(axis=0)[1])}")
            print(f"  Min: {int(sizes.min(axis=0)[0])} x {int(sizes.min(axis=0)[1])}")
            print(f"  Max: {int(sizes.max(axis=0)[0])} x {int(sizes.max(axis=0)[1])}")
        
        if stats['polygon_sizes']:
            areas = np.array(stats['polygon_sizes'])
            print(f"\nAnnotation Sizes (pixels²):")
            print(f"  Average area: {areas.mean():.0f}")
            print(f"  Min area: {areas.min():.0f}")
            print(f"  Max area: {areas.max():.0f}")
        
        print("\n" + "=" * 70 + "\n")
    
    def visualize_sample_images(self, output_dir="visualization_samples", num_samples=5):
        """Visualize sample annotated images"""
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)
        
        logger.info(f"Generating {num_samples} sample visualizations...")
        
        # Randomly select samples
        import random
        sample_indices = random.sample(range(len(self.images)), 
                                       min(num_samples, len(self.images)))
        
        for idx in sample_indices:
            image_file = self.images[idx]
            json_file = image_file.with_suffix(".json")
            
            if not json_file.exists():
                continue
            
            # Load image and annotation
            image = cv2.imread(str(image_file)).copy()
            with open(json_file, 'r') as f:
                data = json.load(f)
            
            # Draw annotations
            for shape in data.get("shapes", []):
                label = shape.get("label", "")
                points = np.array(shape.get("points", []), dtype=np.int32)
                
                if label == "no_good":
                    color = (0, 0, 255)  # Red for defects
                elif label == "good":
                    color = (0, 255, 0)  # Green for good
                else:
                    continue
                
                if len(points) > 0:
                    # Draw polygon
                    cv2.polylines(image, [points], True, color, 2)
                    cv2.fillPoly(image, [points], color, 1)
                    
                    # Add label
                    x, y = points[0]
                    cv2.putText(image, label, (int(x), int(y)-5),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            # Save visualization
            output_file = output_dir / f"sample_{idx}_{image_file.name}"
            cv2.imwrite(str(output_file), image)
            logger.info(f"Saved: {output_file}")
        
        logger.info(f"Visualizations saved to: {output_dir}")
        return output_dir
    
    def plot_statistics(self, stats, output_file="dataset_analysis.png"):
        """Plot statistics visualization"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Dataset Analysis', fontsize=16, fontweight='bold')
        
        # Class distribution
        ax = axes[0, 0]
        classes = list(stats['class_distribution'].keys())
        counts = list(stats['class_distribution'].values())
        colors = ['#ff6b6b', '#51cf66']
        ax.bar(classes, counts, color=colors[:len(classes)])
        ax.set_title('Class Distribution')
        ax.set_ylabel('Count')
        for i, v in enumerate(counts):
            ax.text(i, v + 1, str(v), ha='center', va='bottom')
        
        # Annotations per image
        ax = axes[0, 1]
        ax.hist(stats['annotations_per_image'], bins=20, color='#4ecdc4', edgecolor='black')
        ax.set_title('Annotations per Image')
        ax.set_xlabel('Number of Annotations')
        ax.set_ylabel('Image Count')
        axios = ax.axvline(np.mean(stats['annotations_per_image']), 
                           color='red', linestyle='--', label='Mean')
        
        # Image sizes
        ax = axes[1, 0]
        if stats['image_sizes']:
            sizes = np.array(stats['image_sizes'])
            ax.scatter(sizes[:, 0], sizes[:, 1], alpha=0.6, color='#95a5a6')
            ax.set_title('Image Sizes')
            ax.set_xlabel('Width (pixels)')
            ax.set_ylabel('Height (pixels)')
            ax.grid(True, alpha=0.3)
        
        # Polygon sizes
        ax = axes[1, 1]
        if stats['polygon_sizes']:
            ax.hist(stats['polygon_sizes'], bins=30, color='#f39c12', edgecolor='black')
            ax.set_title('Annotation Sizes')
            ax.set_xlabel('Area (pixels²)')
            ax.set_ylabel('Count')
            ax.set_yscale('log')
        
        plt.tight_layout()
        plt.savefig(output_file, dpi=150)
        logger.info(f"Saved analysis plot to: {output_file}")
        
        return output_file


def main():
    parser = argparse.ArgumentParser(description="Analyze soldering defect dataset")
    parser.add_argument("--labeled-dir", default="Labeled", 
                       help="Directory containing labeled images")
    parser.add_argument("--visualize", action="store_true",
                       help="Generate sample visualizations")
    parser.add_argument("--plot", action="store_true",
                       help="Generate analysis plots")
    parser.add_argument("--num-samples", type=int, default=5,
                       help="Number of sample visualizations")
    
    args = parser.parse_args()
    
    # Create analyzer
    analyzer = DatasetAnalyzer(args.labeled_dir)
    
    # Analyze
    logger.info("Analyzing dataset...")
    stats = analyzer.analyze_annotations()
    
    # Print statistics
    analyzer.print_statistics(stats)
    
    # Generate visualizations
    if args.visualize:
        analyzer.visualize_sample_images(num_samples=args.num_samples)
    
    # Plot statistics
    if args.plot:
        analyzer.plot_statistics(stats)
    
    logger.info("Analysis complete!")


if __name__ == "__main__":
    main()
