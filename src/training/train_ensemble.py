#!/usr/bin/env python3
"""
Training script for ensemble fusion model
"""

import sys
from pathlib import Path

import pandas as pd
import numpy as np
from loguru import logger

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from models.ensemble import LateFusionEnsemble


def main():
    """Train ensemble fusion model on modality scores"""
    
    # Setup logging
    logger.add("logs/training_ensemble.log", rotation="10 MB")
    logger.info("Starting ensemble fusion model training")
    
    # Load processed data
    data_path = "data/processed/AAPL/train.csv"
    
    try:
        logger.info(f"Loading data from {data_path}")
        
        if Path(data_path).exists():
            df = pd.read_csv(data_path)
            logger.info(f"Loaded data: {df.shape}")
        else:
            logger.error(f"Data file not found: {data_path}")
            return
        
        # Use existing target variable
        if 'price_up' in df.columns:
            target_col = 'price_up'
            logger.info(f"Using target variable: {target_col}")
            up_days = df[target_col].sum()
            down_days = (1-df[target_col]).sum()
            logger.info(f"Target distribution - Up days: {up_days}, Down days: {down_days}")
        else:
            logger.error("Target variable 'price_up' not found")
            return
        
        # Find latest model artifacts
        logger.info("Searching for latest model artifacts...")
        
        # Find structured model
        structured_dir = Path("models/artifacts/structured")
        structured_models = list(structured_dir.glob("xgboost_*"))
        latest_structured = (
            max(structured_models, key=lambda x: x.stat().st_mtime)
            if structured_models else None
        )
        
        # Find text model
        text_dir = Path("models/artifacts/text")
        text_models = list(text_dir.glob("logistic_*"))
        latest_text = (
            max(text_models, key=lambda x: x.stat().st_mtime)
            if text_models else None
        )
        
        # Find image model (placeholder)
        image_dir = Path("models/artifacts/image")
        image_models = list(image_dir.glob("*"))
        latest_image = (
            max(image_models, key=lambda x: x.stat().st_mtime)
            if image_models else None
        )
        
        model_dirs = {
            'structured': str(latest_structured) if latest_structured else None,
            'text': str(latest_text) if latest_text else None,
            'image': str(latest_image) if latest_image else None
        }
        
        logger.info("Found model artifacts:")
        for modality, model_dir in model_dirs.items():
            if model_dir:
                logger.info(f"  ✅ {modality}: {model_dir}")
            else:
                logger.info(f"  ❌ {modality}: Not found")
        
        # Initialize and configure ensemble
        ensemble = LateFusionEnsemble(random_state=42)
        
        # Load modality models
        ensemble.load_modality_models(model_dirs)
        
        # Train ensemble fusion model
        logger.info("Training ensemble fusion model...")
        logger.info("This will generate predictions from individual modalities and train fusion")
        
        metrics = ensemble.train(
            df,
            target_col=target_col,
            test_size=0.3,
            use_calibration=True
        )
        
        # Log comprehensive results
        logger.info("ENSEMBLE TRAINING COMPLETED!")
        logger.info("=" * 60)
        
        logger.info("ENSEMBLE PERFORMANCE:")
        logger.info(f"  Train Accuracy: {metrics['train_accuracy']:.4f}")
        logger.info(f"  Test Accuracy: {metrics['test_accuracy']:.4f}")
        logger.info(f"  Train AUC: {metrics['train_auc']:.4f}")
        logger.info(f"  Test AUC: {metrics['test_auc']:.4f}")
        
        logger.info("\nINDIVIDUAL MODALITY COMPARISON:")
        best_individual_acc = 0
        best_modality = ""
        
        for modality, perf in metrics['individual_performance'].items():
            logger.info(f"  {modality}: Acc={perf['accuracy']:.4f}, AUC={perf['auc']:.4f}")
            if perf['accuracy'] > best_individual_acc:
                best_individual_acc = perf['accuracy']
                best_modality = modality
        
        logger.info(f"\nBEST INDIVIDUAL MODALITY: {best_modality} (Acc: {best_individual_acc:.4f})")
        
        # Check acceptance criteria
        ensemble_beats_best = metrics['test_accuracy'] > best_individual_acc
        logger.info(f"\nACCEPTANCE CRITERIA:")
        logger.info(f"  Ensemble accuracy: {metrics['test_accuracy']:.4f}")
        logger.info(f"  Best individual accuracy: {best_individual_acc:.4f}")
        ensemble_outperforms = '✅ YES' if ensemble_beats_best else '❌ NO'
        logger.info(f"  Ensemble outperforms best individual: {ensemble_outperforms}")
        
        if ensemble_beats_best:
            improvement = metrics['test_accuracy'] - best_individual_acc
            logger.info(f"  Improvement: +{improvement:.4f} ({improvement*100:.2f}%)")
        else:
            decline = best_individual_acc - metrics['test_accuracy']
            logger.info(f"  Performance decline: -{decline:.4f} ({decline*100:.2f}%)")
        
        logger.info(f"\nFUSION WEIGHTS:")
        for modality, weight in metrics['fusion_weights'].items():
            logger.info(f"  {modality}: {weight:.4f}")
        
        # Save ensemble model
        logger.info("\nSaving ensemble model...")
        model_dir = ensemble.save_model("models/artifacts/ensemble")
        logger.info(f"Ensemble model saved to: {model_dir}")
        
        # Test loading
        logger.info("Testing ensemble model loading...")
        test_ensemble = LateFusionEnsemble()
        test_ensemble.load_model(model_dir)
        logger.info("✅ Ensemble model loaded successfully!")
        
        # Generate sample predictions
        logger.info("\nGenerating sample ensemble predictions...")
        
        # Use a small subset for demonstration
        sample_df = df.head(5).copy()
        modality_preds = ensemble.get_modality_predictions(sample_df)
        ensemble_proba = ensemble.predict_proba(modality_preds.values)
        
        logger.info("Sample predictions (first 5 samples):")
        logger.info("Date | Structured | Text | Vision | Ensemble | Actual")
        logger.info("-" * 65)
        
        for i in range(len(sample_df)):
            date = sample_df.iloc[i]['date'] if 'date' in sample_df.columns else f"Sample {i+1}"
            p_struct = modality_preds.iloc[i]['p_structured']
            p_text = modality_preds.iloc[i]['p_text']
            p_vision = modality_preds.iloc[i]['p_vision']
            p_ensemble = ensemble_proba[i, 1]  # Probability of class 1
            actual = sample_df.iloc[i][target_col]
            
            pred_line = (
                f"{date} | {p_struct:.3f} | {p_text:.3f} | "
                f"{p_vision:.3f} | {p_ensemble:.3f} | {actual}"
            )
            logger.info(pred_line)
        
        # Final summary
        logger.info("\n" + "=" * 60)
        logger.info("ENSEMBLE FUSION TRAINING SUMMARY")
        logger.info("=" * 60)
        logger.info(f"✅ Ensemble model trained and saved")
        logger.info(f"✅ Input: [p_structured, p_text, p_vision]")
        logger.info(f"✅ Output: p_up (calibrated probabilities)")
        logger.info(f"✅ Saved as: fusion.pkl")
        acceptance_status = '✅' if ensemble_beats_best else '❌'
        performance_text = 'outperforms' if ensemble_beats_best else 'does not outperform'
        acceptance_text = (
            f"{acceptance_status} Acceptance: Ensemble {performance_text} "
            "best single modality"
        )
        logger.info(acceptance_text)
        
        if ensemble_beats_best:
            logger.info("🎉 ENSEMBLE FUSION TRAINING SUCCESSFUL!")
        else:
            warning_msg = (
                "⚠️  Ensemble did not beat best individual modality - "
                "consider hyperparameter tuning"
            )
            logger.warning(warning_msg)
        
    except Exception as e:
        logger.error(f"Error during ensemble training: {e}")
        raise


if __name__ == "__main__":
    main()
