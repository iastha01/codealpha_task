"""
Data Preprocessing Module
Handles data loading, cleaning, and preparation for model training
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')


class DataPreprocessor:
    """
    Handles all data preprocessing tasks including:
    - Loading data
    - Handling missing values
    - Encoding categorical variables
    - Feature scaling
    - Train-test split
    """
    
    def __init__(self, data_path):
        """Initialize preprocessor with data path"""
        self.data_path = data_path
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.label_encoders = {}
        self.scaler = StandardScaler()
        
    def load_data(self):
        """Load the CSV data"""
        print("Loading data...")
        self.df = pd.read_csv(self.data_path)
        print(f"Data shape: {self.df.shape}")
        print(f"Columns: {self.df.columns.tolist()}")
        return self.df
    
    def explore_data(self):
        """Explore and display basic data information"""
        print("\n" + "="*60)
        print("DATA EXPLORATION")
        print("="*60)
        print(f"\nDataset Shape: {self.df.shape}")
        print(f"\nFirst few rows:\n{self.df.head()}")
        print(f"\nData Info:\n{self.df.info()}")
        print(f"\nBasic Statistics:\n{self.df.describe()}")
        print(f"\nMissing Values:\n{self.df.isnull().sum()}")
        print(f"\nData Types:\n{self.df.dtypes}")
        
    def handle_missing_values(self):
        """Handle missing values in the dataset"""
        print("\nHandling missing values...")
        missing = self.df.isnull().sum()
        if missing.sum() > 0:
            print(f"Missing values found:\n{missing[missing > 0]}")
            # Fill numerical columns with median
            numerical_cols = self.df.select_dtypes(include=[np.number]).columns
            for col in numerical_cols:
                if self.df[col].isnull().sum() > 0:
                    self.df[col].fillna(self.df[col].median(), inplace=True)
            
            # Fill categorical columns with mode
            categorical_cols = self.df.select_dtypes(include=['object']).columns
            for col in categorical_cols:
                if self.df[col].isnull().sum() > 0:
                    self.df[col].fillna(self.df[col].mode()[0], inplace=True)
        else:
            print("No missing values found!")
    
    def encode_categorical_features(self):
        """Encode categorical features using LabelEncoder"""
        print("\nEncoding categorical features...")
        categorical_cols = self.df.select_dtypes(include=['object']).columns
        
        for col in categorical_cols:
            if col != 'Car_Name':  # Don't encode car names as they're just identifiers
                le = LabelEncoder()
                self.df[col] = le.fit_transform(self.df[col])
                self.label_encoders[col] = le
                print(f"  {col}: {len(le.classes_)} unique values")
    
    def feature_engineering(self):
        """Create new features from existing ones"""
        print("\nPerforming feature engineering...")
        
        # Age of the car
        if 'Year' in self.df.columns:
            self.df['Car_Age'] = 2024 - self.df['Year']
        
        # Price depreciation
        if 'Selling_Price' in self.df.columns and 'Present_Price' in self.df.columns:
            self.df['Price_Depreciation'] = self.df['Present_Price'] - self.df['Selling_Price']
        
        # Depreciation ratio
        if 'Selling_Price' in self.df.columns and 'Present_Price' in self.df.columns:
            self.df['Depreciation_Ratio'] = (self.df['Selling_Price'] / self.df['Present_Price']).replace([np.inf, -np.inf], 0)
        
        # Mileage efficiency (price per km driven)
        if 'Selling_Price' in self.df.columns and 'Driven_kms' in self.df.columns:
            self.df['Price_Per_KM'] = (self.df['Selling_Price'] / (self.df['Driven_kms'] + 1)).replace([np.inf, -np.inf], 0)
        
        print("New features created: Car_Age, Price_Depreciation, Depreciation_Ratio, Price_Per_KM")
    
    def prepare_features_target(self):
        """Separate features and target variable"""
        print("\nPreparing features and target...")
        
        # Drop unnecessary columns
        cols_to_drop = ['Car_Name', 'Year']  # Year is replaced by Car_Age
        X = self.df.drop(columns=['Selling_Price'] + cols_to_drop)
        y = self.df['Selling_Price']
        
        print(f"Features shape: {X.shape}")
        print(f"Target shape: {y.shape}")
        print(f"Features used: {X.columns.tolist()}")
        
        return X, y
    
    def scale_features(self, X_train, X_test):
        """Scale features using StandardScaler"""
        print("\nScaling features...")
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        return X_train_scaled, X_test_scaled
    
    def preprocess(self, test_size=0.2, random_state=42):
        """Execute complete preprocessing pipeline"""
        print("\n" + "="*60)
        print("STARTING DATA PREPROCESSING PIPELINE")
        print("="*60)
        
        self.load_data()
        self.explore_data()
        self.handle_missing_values()
        self.encode_categorical_features()
        self.feature_engineering()
        
        X, y = self.prepare_features_target()
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        # Scale features
        X_train_scaled, X_test_scaled = self.scale_features(X_train, X_test)
        
        self.X_train = pd.DataFrame(X_train_scaled, columns=X.columns)
        self.X_test = pd.DataFrame(X_test_scaled, columns=X.columns)
        self.y_train = y_train.reset_index(drop=True)
        self.y_test = y_test.reset_index(drop=True)
        
        print(f"\nTraining set size: {self.X_train.shape}")
        print(f"Test set size: {self.X_test.shape}")
        print("Preprocessing completed successfully!")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
