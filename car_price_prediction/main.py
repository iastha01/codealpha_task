"""
Main Script for Car Price Prediction ML Pipeline
Complete workflow from data loading to model evaluation
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data_preprocessing import DataPreprocessor
from model_training import ModelTrainer
from model_evaluation import ModelEvaluator


def main():
    """Execute complete ML pipeline"""
    
    print("\n" + "="*70)
    print(" "*15 + "CAR PRICE PREDICTION - ML PIPELINE")
    print("="*70)
    
    # Configuration
    data_path = 'data/car_data.csv'
    models_dir = 'models'
    
    # Create models directory if it doesn't exist
    Path(models_dir).mkdir(exist_ok=True)
    
    # ============ STEP 1: DATA PREPROCESSING ============
    print("\n[STEP 1/3] PREPROCESSING DATA")
    print("-" * 70)
    
    preprocessor = DataPreprocessor(data_path)
    X_train, X_test, y_train, y_test = preprocessor.preprocess(
        test_size=0.2,
        random_state=42
    )
    
    # ============ STEP 2: MODEL TRAINING ============
    print("\n[STEP 2/3] TRAINING MODELS")
    print("-" * 70)
    
    trainer = ModelTrainer()
    trainer.train_models(X_train, y_train)
    
    # Get feature importance
    print("\nExtracting feature importance from tree-based models...")
    importance = trainer.get_feature_importance(X_train)
    for model_name, features in importance.items():
        print(f"\n{model_name} - Top 5 Features:")
        sorted_features = sorted(features.items(), key=lambda x: x[1], reverse=True)[:5]
        for feat, imp in sorted_features:
            print(f"  {feat}: {imp:.4f}")
    
    # Save best models
    print("\nSaving trained models...")
    for model_name in trainer.trained_models.keys():
        model_path = os.path.join(models_dir, f'{model_name.replace(" ", "_")}.pkl')
        trainer.save_model(model_name, model_path)
    
    # ============ STEP 3: MODEL EVALUATION ============
    print("\n[STEP 3/3] EVALUATING MODELS")
    print("-" * 70)
    
    evaluator = ModelEvaluator()
    results_df = evaluator.evaluate_models(trainer.trained_models, X_test, y_test)
    evaluator.print_results_summary()
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    print("Creating prediction vs actual plots...")
    evaluator.plot_predictions_vs_actual(y_test)
    
    print("Creating residual plots...")
    evaluator.plot_residuals(y_test)
    
    print("Creating metrics comparison chart...")
    evaluator.plot_metrics_comparison()
    
    print("Creating error distribution plots...")
    evaluator.plot_error_distribution(y_test)
    
    # ============ SUMMARY ============
    print("\n" + "="*70)
    print(" "*20 + "PIPELINE EXECUTION COMPLETED")
    print("="*70)
    
    print(f"\n✓ Processed {X_train.shape[0]} training samples")
    print(f"✓ Evaluated on {X_test.shape[0]} test samples")
    print(f"✓ Trained {len(trainer.trained_models)} regression models")
    print(f"✓ Generated 4 visualization files:")
    print("  - predictions_vs_actual.png")
    print("  - residuals.png")
    print("  - metrics_comparison.png")
    print("  - error_distribution.png")
    print(f"✓ Saved {len(trainer.trained_models)} trained models to '{models_dir}/' directory")
    
    print("\n" + "="*70)
    print("Next Steps:")
    print("1. Review generated visualizations")
    print("2. Analyze results in README.md")
    print("3. Experiment with hyperparameter tuning")
    print("4. Deploy best model for production use")
    print("="*70 + "\n")
    
    return results_df


if __name__ == "__main__":
    results = main()
