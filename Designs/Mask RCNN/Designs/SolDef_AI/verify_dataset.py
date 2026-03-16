"""
Dataset Verification Script
Loads the converted COCO dataset and shows statistics
"""

import json
import os
from pathlib import Path

def verify_dataset():
    """Verify the converted COCO dataset"""

    annotations_dir = Path("annotations")
    if not annotations_dir.exists():
        print("❌ annotations/ directory not found")
        return False

    train_file = annotations_dir / "instances_train.json"
    val_file = annotations_dir / "instances_val.json"

    if not train_file.exists() or not val_file.exists():
        print("❌ COCO annotation files not found")
        return False

    # Load train annotations
    with open(train_file, 'r') as f:
        train_data = json.load(f)

    # Load val annotations
    with open(val_file, 'r') as f:
        val_data = json.load(f)

    print("✓ Dataset verification:")
    print(f"  Train images: {len(train_data['images'])}")
    print(f"  Train annotations: {len(train_data['annotations'])}")
    print(f"  Val images: {len(val_data['images'])}")
    print(f"  Val annotations: {len(val_data['annotations'])}")
    print(f"  Categories: {len(train_data['categories'])}")

    # Check categories
    for cat in train_data['categories']:
        print(f"    {cat['id']}: {cat['name']}")

    # Check if images exist (with full path search)
    missing_images = 0
    found_images = 0
    for img in train_data['images'][:10]:  # Check first 10
        img_path = Path(img['file_name'])
        if img_path.exists():
            found_images += 1
        else:
            # Try searching in Dataset directory
            dataset_dir = Path("Dataset")
            found = False
            if dataset_dir.exists():
                for root, dirs, files in os.walk(dataset_dir):
                    if img_path.name in files:
                        found = True
                        break
            if not found:
                missing_images += 1

    print(f"✓ Found {found_images} sample images")
    if missing_images > 0:
        print(f"⚠ {missing_images} sample images missing")

    return True

if __name__ == "__main__":
    verify_dataset()