"""
Quick Start Script
Run this to get started with the soldering defect detection project
"""

import os
import sys
import subprocess
from pathlib import Path


def print_banner():
    """Print project banner"""
    print("\n" + "=" * 70)
    print(" SOLDERING DEFECT DETECTION USING MASK R-CNN ".center(70))
    print("=" * 70 + "\n")


def check_python_version():
    """Check Python version"""
    print("[1/6] Checking Python version...")
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print(f"❌ Python 3.8+ required (found {version.major}.{version.minor})")
        return False
    print(f"✓ Python {version.major}.{version.minor} detected")
    return True


def install_dependencies():
    """Install required dependencies"""
    print("\n[2/6] Installing dependencies...")
    print("This may take a few minutes...\n")
    
    try:
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-q", 
            "-r", "requirements.txt"
        ])
        print("✓ Dependencies installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install dependencies: {e}")
        print("\nTry installing manually:")
        print("  pip install torch torchvision opencv-python numpy")
        print("  pip install 'git+https://github.com/facebookresearch/detectron2.git'")
        return False


def check_datasets():
    """Check if datasets exist"""
    print("\n[3/6] Checking datasets...")
    
    labeled_dir = Path("Labeled")
    dataset_dir = Path("Dataset")
    
    if not labeled_dir.exists() and not dataset_dir.exists():
        print(f"❌ Neither Labeled nor Dataset directory found")
        return False
    
    # Use Dataset/ if available, otherwise fall back to Labeled/
    data_dir = dataset_dir if dataset_dir.exists() else labeled_dir
    
    json_files = list(data_dir.glob("*.json"))
    jpg_files = list(data_dir.glob("*.jpg"))
    
    print(f"✓ Using data directory: {data_dir}")
    print(f"✓ Found {len(jpg_files)} images")
    print(f"✓ Found {len(json_files)} annotation files")
    
    if len(json_files) == 0 or len(jpg_files) == 0:
        print(f"❌ No images or annotations found in {data_dir}")
        return False
    
    return True


def create_directories():
    """Create required directories"""
    print("\n[4/6] Creating directories...")
    
    dirs = ["src", "models", "output", "annotations"]
    for dir_name in dirs:
        Path(dir_name).mkdir(exist_ok=True)
        print(f"✓ Created {dir_name}/")
    
    return True


def verify_imports():
    """Verify key imports work"""
    print("\n[5/6] Verifying imports...")
    
    try:
        import torch
        print(f"✓ PyTorch {torch.__version__}")
        
        import cv2
        print(f"✓ OpenCV {cv2.__version__}")
        
        import detectron2
        print(f"✓ Detectron2")
        
        import numpy
        print(f"✓ NumPy")
        
        return True
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False


def show_next_steps():
    """Show next steps"""
    print("\n[6/6] Setup complete!\n")
    print("=" * 70)
    print(" NEXT STEPS ".center(70))
    print("=" * 70 + "\n")
    
    steps = [
        ("1. Run full pipeline", "python main.py --step all"),
        ("2. Or prepare data only", "python src/data_preparation.py"),
        ("3. Or train model only", "python src/train.py"),
        ("4. Or run inference only", "python src/inference.py"),
        ("5. View documentation", "cat README.md"),
    ]
    
    for title, command in steps:
        print(f"{title}:")
        print(f"  $ {command}\n")
    
    print("=" * 70)
    print("\n📚 For detailed instructions, see README.md")
    print("🔧 For configuration options, edit config.json\n")


def main():
    """Main setup function"""
    print_banner()
    
    checks = [
        ("Python version", check_python_version),
        ("Dependencies", install_dependencies),
        ("Datasets", check_datasets),
        ("Directories", create_directories),
        ("Imports", verify_imports),
    ]
    
    all_passed = True
    for name, check_func in checks:
        result = check_func()
        if not result:
            all_passed = False
            print(f"\n⚠️  {name} check failed")
            break
    
    if all_passed:
        show_next_steps()
        print("✅ All checks passed! Ready to start.\n")
        return 0
    else:
        print("\n❌ Setup incomplete. Please fix the errors above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
