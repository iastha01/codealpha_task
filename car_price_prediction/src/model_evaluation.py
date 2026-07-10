"""
Model Evaluation Module
Handles evaluation metrics and performance analysis for trained models
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_squared_error, 
    mean_absolute_error, 
    r2_score,
    mean_absolute_percentage_error
)
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')


class ModelEvaluator:
    """
    Evaluates trained models using various metrics and visualizations
    """
    
    def __init__(self):
        """Initialize evaluator"""
        self.results = {}
        self.predictions = {}
        sns.set_style("whitegrid")
    
    def evaluate_models(self, trained_models, X_test, y_test):
        """
        Evaluate all trained models
        
        Parameters:
        -----------
        trained_models : dict
            Dictionary of trained model objects
        X_test : array-like
            Test features
        y_test : array-like
            Test target values
        
        Returns:
        --------
        results_df : DataFrame
            DataFrame with evaluation metrics
        """
        print("\n" + "="*60)
        print("MODEL EVALUATION")
        print("="*60)
        
        results_list = []
        
        for model_name, model in trained_models.items():
            print(f"\nEvaluating {model_name}...")
            
            # Make predictions
            y_pred = model.predict(X_test)
            self.predictions[model_name] = y_pred
            
            # Calculate metrics
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            mape = mean_absolute_percentage_error(y_test, y_pred)
            
            results_list.append({
                'Model': model_name,
                'MSE': mse,
                'RMSE': rmse,
                'MAE': mae,
                'R² Score': r2,
                'MAPE': mape
            })
            
            print(f"  RMSE: {rmse:.4f}")
            print(f"  MAE: {mae:.4f}")
            print(f"  R² Score: {r2:.4f}")
            print(f"  MAPE: {mape:.4f}")
        
        self.results = pd.DataFrame(results_list)
        return self.results
    
    def print_results_summary(self):
        """Print summary of evaluation results"""
        print("\n" + "="*60)
        print("EVALUATION RESULTS SUMMARY")
        print("="*60)
        print(self.results.to_string(index=False))
        
        best_r2_idx = self.results['R² Score'].idxmax()
        best_model = self.results.loc[best_r2_idx, 'Model']
        best_r2 = self.results.loc[best_r2_idx, 'R² Score']
        
        print("\n" + "-"*60)
        print(f"Best Performing Model: {best_model}")
        print(f"R² Score: {best_r2:.4f}")
        print("="*60)
    
    def plot_predictions_vs_actual(self, y_test, figsize=(15, 10)):
        """
        Plot predicted vs actual values for all models
        
        Parameters:
        -----------
        y_test : array-like
            Actual test values
        figsize : tuple
            Figure size
        """
        num_models = len(self.predictions)
        fig, axes = plt.subplots(2, 3, figsize=figsize)
        axes = axes.flatten()
        
        for idx, (model_name, y_pred) in enumerate(self.predictions.items()):
            ax = axes[idx]
            ax.scatter(y_test, y_pred, alpha=0.6, edgecolors='k')
            
            # Add perfect prediction line
            min_val = min(y_test.min(), y_pred.min())
            max_val = max(y_test.max(), y_pred.max())
            ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
            
            ax.set_xlabel('Actual Price')
            ax.set_ylabel('Predicted Price')
            ax.set_title(f'{model_name}\nR² = {self.results[self.results["Model"] == model_name]["R² Score"].values[0]:.4f}')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # Hide extra subplots
        for idx in range(num_models, len(axes)):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        plt.savefig('predictions_vs_actual.png', dpi=300, bbox_inches='tight')
        print("Plot saved as 'predictions_vs_actual.png'")
        plt.close()
    
    def plot_residuals(self, y_test, figsize=(15, 10)):
        """
        Plot residuals for all models
        
        Parameters:
        -----------
        y_test : array-like
            Actual test values
        figsize : tuple
            Figure size
        """
        num_models = len(self.predictions)
        fig, axes = plt.subplots(2, 3, figsize=figsize)
        axes = axes.flatten()
        
        for idx, (model_name, y_pred) in enumerate(self.predictions.items()):
            residuals = y_test - y_pred
            ax = axes[idx]
            ax.scatter(y_pred, residuals, alpha=0.6, edgecolors='k')
            ax.axhline(y=0, color='r', linestyle='--', lw=2)
            ax.set_xlabel('Predicted Price')
            ax.set_ylabel('Residuals')
            ax.set_title(f'{model_name}\nResidual Plot')
            ax.grid(True, alpha=0.3)
        
        # Hide extra subplots
        for idx in range(num_models, len(axes)):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        plt.savefig('residuals.png', dpi=300, bbox_inches='tight')
        print("Plot saved as 'residuals.png'")
        plt.close()
    
    def plot_metrics_comparison(self, figsize=(14, 6)):
        """
        Plot comparison of evaluation metrics across models
        
        Parameters:
        -----------
        figsize : tuple
            Figure size
        """
        fig, axes = plt.subplots(1, 3, figsize=figsize)
        
        # RMSE comparison
        self.results.sort_values('RMSE').plot(x='Model', y='RMSE', kind='bar', ax=axes[0], legend=False, color='coral')
        axes[0].set_title('RMSE Comparison (Lower is Better)')
        axes[0].set_ylabel('RMSE')
        axes[0].tick_params(axis='x', rotation=45)
        
        # MAE comparison
        self.results.sort_values('MAE').plot(x='Model', y='MAE', kind='bar', ax=axes[1], legend=False, color='skyblue')
        axes[1].set_title('MAE Comparison (Lower is Better)')
        axes[1].set_ylabel('MAE')
        axes[1].tick_params(axis='x', rotation=45)
        
        # R² Score comparison
        self.results.sort_values('R² Score', ascending=False).plot(x='Model', y='R² Score', kind='bar', ax=axes[2], legend=False, color='lightgreen')
        axes[2].set_title('R² Score Comparison (Higher is Better)')
        axes[2].set_ylabel('R² Score')
        axes[2].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig('metrics_comparison.png', dpi=300, bbox_inches='tight')
        print("Plot saved as 'metrics_comparison.png'")
        plt.close()
    
    def plot_error_distribution(self, y_test, figsize=(15, 5)):
        """
        Plot error distribution for all models
        
        Parameters:
        -----------
        y_test : array-like
            Actual test values
        figsize : tuple
            Figure size
        """
        num_models = len(self.predictions)
        fig, axes = plt.subplots(1, 3, figsize=figsize)
        
        models_to_plot = list(self.predictions.keys())[:3]
        
        for idx, model_name in enumerate(models_to_plot):
            y_pred = self.predictions[model_name]
            errors = np.abs(y_test - y_pred)
            
            axes[idx].hist(errors, bins=30, edgecolor='black', alpha=0.7, color='steelblue')
            axes[idx].axvline(errors.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {errors.mean():.2f}')
            axes[idx].set_xlabel('Absolute Error')
            axes[idx].set_ylabel('Frequency')
            axes[idx].set_title(f'{model_name}\nError Distribution')
            axes[idx].legend()
            axes[idx].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('error_distribution.png', dpi=300, bbox_inches='tight')
        print("Plot saved as 'error_distribution.png'")
        plt.close()
