"""
Main Pipeline Script
Orchestrates data preparation, training, and inference
"""

import os
import sys
import argparse
from pathlib import Path
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def setup_environment():
    """Setup project environment"""
    project_root = Path(__file__).parent.parent
    sys.path.insert(0, str(project_root / "src"))
    return project_root


def prepare_data(project_root):
    """Prepare dataset"""
    logger.info("=" * 50)
    logger.info("STEP 1: Data Preparation")
    logger.info("=" * 50)
    
    try:
        from src.data_preparation import CVATToCOCOConverter
        
        labeled_dir = project_root / "Labeled"
        output_dir = project_root / "annotations"
        
        # Check if annotations already exist
        if (output_dir / "instances_train.json").exists() and \
           (output_dir / "instances_val.json").exists():
            logger.info("Annotations already exist. Skipping data preparation.")
            return True
        
        logger.info(f"Converting dataset from CVAT format to COCO format...")
        logger.info(f"Input directory: {labeled_dir}")
        logger.info(f"Output directory: {output_dir}")
        
        converter = CVATToCOCOConverter(str(labeled_dir), str(output_dir))
        train_data, val_data = converter.convert_dataset(train_split=0.8)
        
        logger.info("Data preparation completed successfully!")
        return True
    
    except Exception as e:
        logger.error(f"Data preparation failed: {e}")
        return False


def train_model(project_root):
    """Train Mask R-CNN model"""
    logger.info("=" * 50)
    logger.info("STEP 2: Model Training")
    logger.info("=" * 50)
    
    try:
        from src.train import SolderingDefectTrainer
        
        logger.info("Initializing trainer...")
        trainer = SolderingDefectTrainer()
        
        logger.info("Starting training process...")
        trainer.train()
        
        logger.info("Training completed successfully!")
        return True
    
    except Exception as e:
        logger.error(f"Training failed: {e}")
        logger.error("Make sure all dependencies are installed: pip install -r requirements.txt")
        return False


def run_inference(project_root):
    """Run inference on test images"""
    logger.info("=" * 50)
    logger.info("STEP 3: Inference and Evaluation")
    logger.info("=" * 50)
    
    try:
        from src.inference import SolderingDefectInference
        
        logger.info("Initializing inference module...")
        inference = SolderingDefectInference()
        
        # Process labeled images as test set
        test_dir = project_root / "Labeled"
        output_vis_dir = project_root / "output" / "visualizations"
        output_json_dir = project_root / "output" / "predictions"
        
        logger.info(f"Running inference on test images in: {test_dir}")
        results = inference.process_directory(
            str(test_dir),
            output_visualization_dir=str(output_vis_dir),
            output_json_dir=str(output_json_dir)
        )
        
        logger.info(f"Inference completed! Processed {len(results)} images")
        logger.info(f"Visualizations saved to: {output_vis_dir}")
        logger.info(f"Predictions saved to: {output_json_dir}")
        return True
    
    except Exception as e:
        logger.error(f"Inference failed: {e}")
        return False


def main():
    """Main pipeline"""
    parser = argparse.ArgumentParser(
        description="Soldering Defect Detection Pipeline"
    )
    parser.add_argument(
        "--step",
        type=str,
        choices=["all", "prepare", "train", "inference"],
        default="all",
        help="Which step to execute"
    )
    parser.add_argument(
        "--skip-prepare",
        action="store_true",
        help="Skip data preparation step"
    )
    
    args = parser.parse_args()
    
    # Setup environment
    project_root = setup_environment()
    logger.info(f"Project root: {project_root}")
    logger.info(f"Python version: {sys.version}")
    
    import torch
    logger.info(f"PyTorch version: {torch.__version__}")
    logger.info(f"Using GPU: {torch.cuda.is_available()}")
    
    success = True
    
    # Execute pipeline steps
    if args.step in ["all", "prepare"] and not args.skip_prepare:
        success = success and prepare_data(project_root)
        if not success:
            logger.error("Data preparation failed. Exiting.")
            sys.exit(1)
    
    if args.step in ["all", "train"]:
        success = success and train_model(project_root)
        if not success:
            logger.error("Training failed. You can still run inference with existing model.")
    
    if args.step in ["all", "inference"]:
        success = success and run_inference(project_root)
    
    # Summary
    logger.info("=" * 50)
    logger.info("Pipeline Summary")
    logger.info("=" * 50)
    logger.info(f"Status: {'SUCCESS' if success else 'COMPLETED WITH ERRORS'}")
    logger.info(f"Project root: {project_root}")
    logger.info(f"Output directory: {project_root / 'output'}")
    logger.info(f"Models directory: {project_root / 'models'}")
    logger.info("=" * 50)
    
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
