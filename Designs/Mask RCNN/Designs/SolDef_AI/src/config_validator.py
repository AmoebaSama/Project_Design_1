"""
Configuration Validator
Validates project setup and configuration
"""

import os
import sys
import json
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ConfigValidator:
    """Validate project configuration and setup"""
    
    def __init__(self, project_root=None):
        if project_root is None:
            project_root = Path(__file__).parent.parent
        self.project_root = Path(project_root)
        self.issues = []
        self.warnings = []
        self.info = []
    
    def validate_all(self):
        """Run all validations"""
        logger.info("Validating project setup...")
        
        self.validate_directory_structure()
        self.validate_datasets()
        self.validate_annotations()
        self.validate_config()
        self.validate_dependencies()
        
        return len(self.issues) == 0
    
    def validate_directory_structure(self):
        """Validate project directory structure"""
        logger.info("Checking directory structure...")
        
        required_dirs = {
            "Labeled": "Annotated images directory",
            "Dataset": "Raw dataset directory",
            "src": "Source code directory",
            "models": "Models directory",
            "output": "Output directory"
        }
        
        for dir_name, description in required_dirs.items():
            dir_path = self.project_root / dir_name
            if not dir_path.exists():
                if dir_name == "models" or dir_name == "output":
                    self.info.append(f"Will create {dir_name}/ directory")
                else:
                    self.issues.append(f"Missing required directory: {dir_name}/ ({description})")
            else:
                self.info.append(f"✓ Found {dir_name}/ directory")
    
    def validate_datasets(self):
        """Validate dataset files"""
        logger.info("Checking dataset files...")
        
        labeled_dir = self.project_root / "Labeled"
        if not labeled_dir.exists():
            self.issues.append("Labeled directory not found")
            return
        
        jpg_files = list(labeled_dir.glob("*.jpg"))
        json_files = list(labeled_dir.glob("*.json"))
        
        if len(jpg_files) == 0:
            self.issues.append("No JPG image files found in Labeled/")
        else:
            self.info.append(f"✓ Found {len(jpg_files)} image files")
        
        if len(json_files) == 0:
            self.issues.append("No JSON annotation files found in Labeled/")
        else:
            self.info.append(f"✓ Found {len(json_files)} annotation files")
        
        # Check for paired files
        jpg_names = {f.stem for f in jpg_files}
        json_names = {f.stem for f in json_files}
        unpaired = jpg_names.symmetric_difference(json_names)
        
        if unpaired:
            msg = f"Found {len(unpaired)} unpaired image/annotation files"
            self.warnings.append(msg)
    
    def validate_annotations(self):
        """Validate annotation file format"""
        logger.info("Checking annotation format...")
        
        labeled_dir = self.project_root / "Labeled"
        json_files = list(labeled_dir.glob("*.json"))
        
        if not json_files:
            return
        
        # Check first few annotations
        sample_size = min(3, len(json_files))
        valid_count = 0
        
        for json_file in json_files[:sample_size]:
            try:
                with open(json_file, 'r') as f:
                    data = json.load(f)
                
                # Check required fields
                if "shapes" not in data:
                    self.warnings.append(f"Missing 'shapes' in {json_file.name}")
                    continue
                
                # Check shape format
                valid_shapes = 0
                for shape in data.get("shapes", []):
                    if "label" in shape and "points" in shape:
                        if len(shape.get("points", [])) >= 3:
                            valid_shapes += 1
                
                if valid_shapes > 0:
                    valid_count += 1
            
            except json.JSONDecodeError as e:
                self.issues.append(f"Invalid JSON in {json_file.name}: {e}")
        
        if valid_count > 0:
            self.info.append(f"✓ {valid_count}/{sample_size} annotation files valid")
        else:
            self.issues.append("No valid annotation files found")
    
    def validate_config(self):
        """Validate configuration file"""
        logger.info("Checking configuration...")
        
        config_file = self.project_root / "config.json"
        
        if not config_file.exists():
            self.warnings.append("config.json not found (will use defaults)")
            return
        
        try:
            with open(config_file, 'r') as f:
                config = json.load(f)
            
            # Check required sections
            required_sections = ["DATASET", "MODEL", "TRAINING"]
            for section in required_sections:
                if section in config:
                    self.info.append(f"✓ Found {section} configuration")
                else:
                    self.warnings.append(f"Missing {section} configuration")
        
        except json.JSONDecodeError as e:
            self.issues.append(f"Invalid JSON in config.json: {e}")
    
    def validate_dependencies(self):
        """Validate required Python packages"""
        logger.info("Checking dependencies...")
        
        required_packages = {
            'torch': 'PyTorch',
            'cv2': 'OpenCV',
            'numpy': 'NumPy',
            'PIL': 'Pillow',
            'scipy': 'SciPy',
            'sklearn': 'scikit-learn'
        }
        
        optional_packages = {
            'detectron2': 'Detectron2',
            'matplotlib': 'Matplotlib',
            'skimage': 'scikit-image'
        }
        
        # Check required packages
        for module_name, package_name in required_packages.items():
            try:
                __import__(module_name)
                self.info.append(f"✓ {package_name} installed")
            except ImportError:
                self.issues.append(f"Missing required package: {package_name}")
        
        # Check optional packages
        for module_name, package_name in optional_packages.items():
            try:
                __import__(module_name)
                self.info.append(f"✓ {package_name} installed")
            except ImportError:
                self.warnings.append(f"Missing optional package: {package_name}")
    
    def print_report(self):
        """Print validation report"""
        print("\n" + "=" * 70)
        print(" CONFIGURATION VALIDATION REPORT ".center(70))
        print("=" * 70 + "\n")
        
        # Info messages
        if self.info:
            print("ℹ️  INFORMATION:")
            for msg in self.info:
                print(f"  • {msg}")
            print()
        
        # Warnings
        if self.warnings:
            print("⚠️  WARNINGS:")
            for msg in self.warnings:
                print(f"  • {msg}")
            print()
        
        # Issues
        if self.issues:
            print("❌ ISSUES (must fix):")
            for msg in self.issues:
                print(f"  • {msg}")
            print()
        
        # Summary
        if self.issues:
            status = "❌ VALIDATION FAILED"
        elif self.warnings:
            status = "⚠️  VALIDATION PASSED (with warnings)"
        else:
            status = "✅ VALIDATION PASSED"
        
        print("=" * 70)
        print(status.center(70))
        print("=" * 70 + "\n")
        
        return len(self.issues) == 0


def main():
    """Main validation function"""
    project_root = Path(__file__).parent.parent
    
    validator = ConfigValidator(project_root)
    success = validator.validate_all()
    validator.print_report()
    
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
