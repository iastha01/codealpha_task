"""
Model Training Module
Handles training of various regression models for car price prediction
"""

import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import PolynomialFeatures
import pickle
import warnings
warnings.filterwarnings('ignore')


class ModelTrainer:
    """
    Trains and manages multiple regression models for price prediction
    """
    
    def __init__(self):
        """Initialize model trainer"""
        self.models = {}
        self.trained_models = {}
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize all regression models"""
        print("Initializing models...")
        self.models = {
            'Linear Regression': LinearRegression(),
            'Ridge Regression': Ridge(alpha=1.0),
            'Lasso Regression': Lasso(alpha=0.1),
            'Random Forest': RandomForestRegressor(
                n_estimators=100,
                max_depth=20,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            ),
            'Gradient Boosting': GradientBoostingRegressor(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                min_samples_split=5,
                random_state=42
            ),
            'Support Vector Regressor': SVR(kernel='rbf', C=100, epsilon=0.1)
        }
        print(f"Models initialized: {list(self.models.keys())}")
    
    def train_models(self, X_train, y_train):
        """
        Train all models
        
        Parameters:
        -----------
        X_train : array-like
            Training features
        y_train : array-like
            Training target values
        """
        print("\n" + "="*60)
        print("TRAINING REGRESSION MODELS")
        print("="*60)
        
        for model_name, model in self.models.items():
            print(f"\nTraining {model_name}...")
            try:
                model.fit(X_train, y_train)
                self.trained_models[model_name] = model
                print(f"✓ {model_name} trained successfully!")
            except Exception as e:
                print(f"✗ Error training {model_name}: {str(e)}")
        
        print("\n" + "-"*60)
        print(f"Total models trained: {len(self.trained_models)}/{len(self.models)}")
    
    def get_feature_importance(self, X_train):
        """Get feature importance from tree-based models"""
        importance_dict = {}
        
        for model_name in ['Random Forest', 'Gradient Boosting']:
            if model_name in self.trained_models:
                model = self.trained_models[model_name]
                importance = model.feature_importances_
                importance_dict[model_name] = dict(zip(X_train.columns, importance))
        
        return importance_dict
    
    def save_model(self, model_name, file_path):
        """
        Save trained model to file
        
        Parameters:
        -----------
        model_name : str
            Name of the model to save
        file_path : str
            Path to save the model
        """
        if model_name in self.trained_models:
            with open(file_path, 'wb') as f:
                pickle.dump(self.trained_models[model_name], f)
            print(f"Model '{model_name}' saved to {file_path}")
        else:
            print(f"Model '{model_name}' not found in trained models")
    
    def load_model(self, file_path):
        """
        Load trained model from file
        
        Parameters:
        -----------
        file_path : str
            Path to load the model from
        
        Returns:
        --------
        model : sklearn estimator
            Loaded model
        """
        with open(file_path, 'rb') as f:
            model = pickle.load(f)
        print(f"Model loaded from {file_path}")
        return model
