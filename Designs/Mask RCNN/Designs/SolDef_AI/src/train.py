"""
Mask R-CNN Training Script for Soldering Defect Detection
Uses Detectron2 framework for instance segmentation
"""

import os
import sys
import json
import torch
from pathlib import Path

# Detectron2 imports
from detectron2.config import get_cfg
from detectron2.engine import DefaultTrainer, create_ddp_model
from detectron2.data import MetadataCatalog, DatasetCatalog
from detectron2.data.datasets import register_coco_instances
from detectron2.evaluation import COCOEvaluator, inference_on_dataset
from detectron2.data import build_detection_test_loader
from detectron2 import model_zoo
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SolderingDefectTrainer:
    """
    Mask R-CNN trainer for soldering defect detection on PCBs
    """
    
    def __init__(self, config_file_path=None):
        """
        Initialize trainer with configuration
        
        Args:
            config_file_path: Path to custom config JSON (optional)
        """
        self.cfg = get_cfg()
        self.project_root = Path(__file__).parent.parent
        # Prefer Dataset/ if it exists, otherwise fall back to Labeled/
        candidate_data_dirs = [self.project_root / "Dataset", self.project_root / "Labeled"]
        self.data_dir = next((d for d in candidate_data_dirs if d.exists()), self.project_root / "Labeled")
        self.annotations_dir = self.project_root / "annotations"
        self.output_dir = self.project_root / "output"
        self.models_dir = self.project_root / "models"
        
        # Create output directories
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        
        # Load config if provided
        if config_file_path and os.path.exists(config_file_path):
            self.load_custom_config(config_file_path)
        else:
            self.setup_default_config()
    
    def setup_default_config(self):
        """Setup default Mask R-CNN configuration"""
        # Use Mask R-CNN ResNet50 FPN backbone
        self.cfg.merge_from_file(
            model_zoo.get_config_file(
                "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
            )
        )
        
        # Load pretrained weights
        self.cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(
            "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
        )
        
        # Dataset configuration
        self.cfg.DATASETS.TRAIN = ("soldering_defect_train",)
        self.cfg.DATASETS.TEST = ("soldering_defect_val",)
        
        # Training configuration
        self.cfg.DATALOADER.NUM_WORKERS = 4
        self.cfg.MODEL.ROI_HEADS.NUM_CLASSES = 2  # no_good, good
        self.cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
        
        # Solver configuration
        self.cfg.SOLVER.IMS_PER_BATCH = 4
        self.cfg.SOLVER.BASE_LR = 0.00025
        self.cfg.SOLVER.MAX_ITER = 10000
        self.cfg.SOLVER.STEPS = (5000, 8000)
        self.cfg.SOLVER.GAMMA = 0.1
        self.cfg.SOLVER.WARMUP_ITERS = 500
        
        # Checkpoint configuration
        self.cfg.MODEL.BACKBONE.FREEZE_AT = 2
        self.cfg.SOLVER.CHECKPOINT_PERIOD = 500
        
        # Output configuration
        self.cfg.OUTPUT_DIR = str(self.output_dir)
        
        # Device configuration
        self.cfg.MODEL.DEVICE = "cpu"  # Force CPU for now
        
        logger.info(f"Using device: {self.cfg.MODEL.DEVICE}")
    
    def load_custom_config(self, config_path):
        """Load training configuration from JSON file"""
        try:
            with open(config_path, 'r') as f:
                custom_config = json.load(f)
            
            # Apply custom configuration
            for key, value in custom_config.items():
                if hasattr(self.cfg, key):
                    setattr(self.cfg, key, value)
            
            logger.info(f"Loaded custom configuration from {config_path}")
        except Exception as e:
            logger.warning(f"Failed to load custom config: {e}")
            self.setup_default_config()
    
    def register_datasets(self):
        """Register COCO format datasets with Detectron2"""
        
        # Unregister if already exists
        for dataset_name in ["soldering_defect_train", "soldering_defect_val"]:
            if dataset_name in DatasetCatalog.list():
                DatasetCatalog.remove(dataset_name)
            if dataset_name in MetadataCatalog.list():
                MetadataCatalog.remove(dataset_name)
        
        # Register training dataset
        train_annotations_file = self.annotations_dir / "instances_train.json"
        if train_annotations_file.exists():
            register_coco_instances(
                "soldering_defect_train",
                {},
                str(train_annotations_file),
                str(self.data_dir)
            )
            logger.info(f"Registered training dataset: {train_annotations_file}")
        else:
            logger.error(f"Training annotations not found: {train_annotations_file}")
            raise FileNotFoundError(f"Training annotations file not found")
        
        # Register validation dataset
        val_annotations_file = self.annotations_dir / "instances_val.json"
        if val_annotations_file.exists():
            register_coco_instances(
                "soldering_defect_val",
                {},
                str(val_annotations_file),
                str(self.data_dir)
            )
            logger.info(f"Registered validation dataset: {val_annotations_file}")
        else:
            logger.error(f"Validation annotations not found: {val_annotations_file}")
            raise FileNotFoundError(f"Validation annotations file not found")
        
        # Setup metadata
        soldering_metadata = MetadataCatalog.get("soldering_defect_train")
        soldering_metadata.thing_classes = ["no_good", "good"]
        soldering_metadata.thing_colors = [(255, 0, 0), (0, 255, 0)]
        
        logger.info("Datasets registered successfully")
    
    def train(self):
        """Train Mask R-CNN model"""
        
        # Register datasets
        self.register_datasets()
        
        # Create trainer
        logger.info("Starting training...")
        trainer = DefaultTrainer(self.cfg)
        trainer.resume_or_load(resume=False)
        
        # Train
        trainer.train()
        
        # Save final model
        final_model_path = self.models_dir / "model_final.pth"
        torch.save(trainer.model.state_dict(), str(final_model_path))
        logger.info(f"Final model saved to: {final_model_path}")
        
        # Evaluate
        self.evaluate()
        
        return trainer
    
    def evaluate(self):
        """Evaluate model on validation set"""
        
        logger.info("Starting evaluation...")
        
        # Create evaluator
        evaluator = COCOEvaluator("soldering_defect_val", self.cfg, False, 
                                   output_dir=str(self.output_dir))
        val_loader = build_detection_test_loader(self.cfg, "soldering_defect_val")
        
        # Run evaluation
        results = inference_on_dataset(
            self.cfg.MODEL if hasattr(self.cfg, 'MODEL') else None,
            val_loader,
            evaluator
        )
        
        logger.info("Evaluation results:")
        logger.info(results)
        
        return results
    
    def get_config(self):
        """Return current configuration"""
        return self.cfg


def main():
    """Main training function"""
    
    # Initialize trainer
    trainer_obj = SolderingDefectTrainer()
    
    # Start training
    trainer_obj.train()
    
    logger.info("Training completed!")


if __name__ == "__main__":
    main()
