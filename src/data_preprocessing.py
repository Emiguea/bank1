import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline


class DataPreprocessor:
    def __init__(self):
        self.label_encoders = {}
        self.onehot_encoders = {}
        self.scaler = StandardScaler()
        self.bin_edges = {}
        
    def load_data(self, file_path):
        if file_path.endswith('.csv'):
            return pd.read_csv(file_path)
        elif file_path.endswith('.xlsx') or file_path.endswith('.xls'):
            return pd.read_excel(file_path)
        else:
            raise ValueError("Unsupported file format. Please use CSV or Excel.")
    
    def encode_categorical_features(self, df, categorical_columns, method='label'):
        df_encoded = df.copy()
        
        for col in categorical_columns:
            if method == 'label':
                if col not in self.label_encoders:
                    self.label_encoders[col] = LabelEncoder()
                df_encoded[col] = self.label_encoders[col].fit_transform(df_encoded[col].astype(str))
            
            elif method == 'onehot':
                if col not in self.onehot_encoders:
                    self.onehot_encoders[col] = OneHotEncoder(sparse=False, drop='first', handle_unknown='ignore')
                
                encoded = self.onehot_encoders[col].fit_transform(df_encoded[[col]])
                encoded_df = pd.DataFrame(
                    encoded, 
                    columns=[f"{col}_{cat}" for cat in self.onehot_encoders[col].categories_[0][1:]],
                    index=df_encoded.index
                )
                df_encoded = pd.concat([df_encoded.drop(col, axis=1), encoded_df], axis=1)
        
        return df_encoded
    
    def bin_continuous_features(self, df, continuous_columns, n_bins=5, strategy='quantile'):
        df_binned = df.copy()
        
        for col in continuous_columns:
            if strategy == 'quantile':
                df_binned[f"{col}_binned"], bin_edges = pd.qcut(
                    df_binned[col], q=n_bins, labels=False, retbins=True, duplicates='drop'
                )
            elif strategy == 'equal':
                df_binned[f"{col}_binned"], bin_edges = pd.cut(
                    df_binned[col], bins=n_bins, labels=False, retbins=True
                )
            
            self.bin_edges[col] = bin_edges
        
        return df_binned
    
    def handle_missing_values(self, df, strategy='mean'):
        df_filled = df.copy()
        
        if strategy == 'mean':
            for col in df_filled.columns:
                if df_filled[col].dtype in ['int64', 'float64']:
                    df_filled[col] = df_filled[col].fillna(df_filled[col].mean())
                else:
                    df_filled[col] = df_filled[col].fillna(df_filled[col].mode()[0] if not df_filled[col].mode().empty else 'Unknown')
        
        elif strategy == 'median':
            for col in df_filled.columns:
                if df_filled[col].dtype in ['int64', 'float64']:
                    df_filled[col] = df_filled[col].fillna(df_filled[col].median())
                else:
                    df_filled[col] = df_filled[col].fillna(df_filled[col].mode()[0] if not df_filled[col].mode().empty else 'Unknown')
        
        elif strategy == 'drop':
            df_filled = df_filled.dropna()
        
        return df_filled
    
    def scale_features(self, X, fit=True):
        if fit:
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = self.scaler.transform(X)
        return X_scaled
    
    def handle_class_imbalance(self, X, y, sampling_strategy='combined'):
        if sampling_strategy == 'smote':
            smote = SMOTE(random_state=42)
            X_resampled, y_resampled = smote.fit_resample(X, y)
        
        elif sampling_strategy == 'undersample':
            undersampler = RandomUnderSampler(random_state=42)
            X_resampled, y_resampled = undersampler.fit_resample(X, y)
        
        elif sampling_strategy == 'combined':
            over = SMOTE(sampling_strategy=0.5, random_state=42)
            under = RandomUnderSampler(sampling_strategy=0.8, random_state=42)
            steps = [('o', over), ('u', under)]
            pipeline = Pipeline(steps=steps)
            X_resampled, y_resampled = pipeline.fit_resample(X, y)
        
        else:
            X_resampled, y_resampled = X, y
        
        return X_resampled, y_resampled
    
    def split_data(self, X, y, test_size=0.2, random_state=42):
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        return X_train, X_test, y_train, y_test
    
    def preprocess_pipeline(self, df, target_column, categorical_columns=None, 
                             continuous_columns=None, test_size=0.2, 
                             sampling_strategy='combined', encoding_method='label'):
        
        if categorical_columns is None:
            categorical_columns = df.select_dtypes(include=['object', 'category']).columns.tolist()
            if target_column in categorical_columns:
                categorical_columns.remove(target_column)
        
        if continuous_columns is None:
            continuous_columns = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
            if target_column in continuous_columns:
                continuous_columns.remove(target_column)
        
        df = self.handle_missing_values(df)
        
        df = self.encode_categorical_features(df, categorical_columns, method=encoding_method)
        
        if continuous_columns:
            df = self.bin_continuous_features(df, continuous_columns, n_bins=5)
        
        X = df.drop(target_column, axis=1)
        y = df[target_column]
        
        if y.dtype == 'object':
            label_encoder = LabelEncoder()
            y = label_encoder.fit_transform(y)
        
        X_train, X_test, y_train, y_test = self.split_data(X, y, test_size=test_size)
        
        X_train_scaled = self.scale_features(X_train, fit=True)
        X_test_scaled = self.scale_features(X_test, fit=False)
        
        X_train_resampled, y_train_resampled = self.handle_class_imbalance(
            X_train_scaled, y_train, sampling_strategy=sampling_strategy
        )
        
        return {
            'X_train': X_train_resampled,
            'X_test': X_test_scaled,
            'y_train': y_train_resampled,
            'y_test': y_test,
            'X_train_original': X_train_scaled,
            'feature_names': X.columns.tolist()
        }
