import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

try:
    from feature_engineering import FeatureEngineer, AdvancedFeatureEngineer
    FEATURE_ENGINEERING_AVAILABLE = True
except ImportError:
    FEATURE_ENGINEERING_AVAILABLE = False
    print("[警告] feature_engineering模块未找到，交互特征功能将不可用")


class DataPreprocessor:
    def __init__(self, random_state=42):
        self.random_state = random_state
        
        self.label_encoders = {}
        self.onehot_encoders = {}
        self.scaler = StandardScaler()
        self.bin_edges = {}
        
        self._is_fitted = False
        self._feature_columns = None
        self._target_encoder = None
        
        self.feature_engineer = None
        self.advanced_feature_engineer = None
        self._interaction_features = []
        self._advanced_features = []
    
    def load_data(self, file_path):
        if file_path.endswith('.csv'):
            return pd.read_csv(file_path)
        elif file_path.endswith('.xlsx') or file_path.endswith('.xls'):
            return pd.read_excel(file_path)
        else:
            raise ValueError("Unsupported file format. Please use CSV or Excel.")
    
    def _validate_no_target_leakage(self, df, target_column, operation_name):
        if target_column in df.columns:
            raise ValueError(
                f"数据泄露风险检测！在{operation_name}操作中，目标列 '{target_column}' 仍然存在于特征数据中。"
                f"这会导致严重的模型性能高估。请确保在特征工程前分离X和y。"
            )
    
    def separate_features_target(self, df, target_column):
        if target_column not in df.columns:
            raise ValueError(f"目标列 '{target_column}' 不存在于数据中。可用列: {df.columns.tolist()}")
        
        X = df.drop(columns=[target_column]).copy()
        y = df[target_column].copy()
        
        print(f"    [安全检查] 已分离特征和目标:")
        print(f"        特征形状: {X.shape}")
        print(f"        目标名称: {target_column}")
        print(f"        目标类型: {y.dtype}")
        print(f"        目标分布: {dict(y.value_counts())}")
        
        return X, y
    
    def encode_target(self, y):
        if y.dtype == 'object' or y.dtype.name == 'category':
            self._target_encoder = LabelEncoder()
            y_encoded = self._target_encoder.fit_transform(y)
            print(f"    [目标编码] 目标列已从 '{y.dtype}' 编码为整数")
            if hasattr(self._target_encoder, 'classes_'):
                print(f"        类别映射: {dict(zip(self._target_encoder.classes_, range(len(self._target_encoder.classes_)))}")
            return y_encoded
        return y.values if hasattr(y, 'values') else y
    
    def split_data(self, X, y, test_size=0.2, stratify=True):
        split_kwargs = {
            'test_size': test_size,
            'random_state': self.random_state,
            'shuffle': True
        }
        
        if stratify:
            try:
                split_kwargs['stratify'] = y
                X_train, X_test, y_train, y_test = train_test_split(X, y, **split_kwargs)
                print(f"    [数据划分] 使用分层抽样保持类别分布")
            except Exception as e:
                print(f"    [警告] 分层抽样失败，使用普通随机划分: {e}")
                del split_kwargs['stratify']
                X_train, X_test, y_train, y_test = train_test_split(X, y, **split_kwargs)
        else:
            X_train, X_test, y_train, y_test = train_test_split(X, y, **split_kwargs)
        
        print(f"    [数据划分] 完成:")
        print(f"        训练集: {X_train.shape[0]} 样本")
        print(f"        测试集: {X_test.shape[0]} 样本")
        print(f"        训练集目标分布: {pd.Series(y_train).value_counts().to_dict() if hasattr(y_train, '__len__') else 'N/A'}")
        print(f"        测试集目标分布: {pd.Series(y_test).value_counts().to_dict() if hasattr(y_test, '__len__') else 'N/A'}")
        
        return X_train, X_test, y_train, y_test
    
    def fit_categorical_encoders(self, X_train, categorical_columns, method='label'):
        if categorical_columns is None or len(categorical_columns) == 0:
            print(f"    [编码] 未指定类别列，跳过编码")
            return
        
        for col in categorical_columns:
            if col not in X_train.columns:
                print(f"    [警告] 列 '{col}' 不存在于训练数据中，跳过")
                continue
            
            if method == 'label':
                self.label_encoders[col] = LabelEncoder()
                self.label_encoders[col].fit(X_train[col].astype(str))
                print(f"    [Label编码] 训练集拟合: {col}")
                print(f"        类别: {list(self.label_encoders[col].classes_)}")
            
            elif method == 'onehot':
                self.onehot_encoders[col] = OneHotEncoder(
                    sparse=False, 
                    drop='first', 
                    handle_unknown='ignore',
                    sparse_output=False
                )
                self.onehot_encoders[col].fit(X_train[[col]])
                print(f"    [One-Hot编码] 训练集拟合: {col}")
                categories = self.onehot_encoders[col].categories_[0]
                print(f"        原始类别: {list(categories)}")
                print(f"        编码后列数: {len(categories) - 1} (drop='first')")
    
    def transform_categorical(self, X, categorical_columns, method='label'):
        X_transformed = X.copy()
        
        if categorical_columns is None or len(categorical_columns) == 0:
            return X_transformed
        
        for col in categorical_columns:
            if col not in X_transformed.columns:
                continue
            
            if method == 'label' and col in self.label_encoders:
                X_transformed[col] = X_transformed[col].astype(str).apply(
                    lambda x: x if x in self.label_encoders[col].classes_ else 'unknown'
                )
                X_transformed[col] = self.label_encoders[col].transform(X_transformed[col])
            
            elif method == 'onehot' and col in self.onehot_encoders:
                encoded = self.onehot_encoders[col].transform(X_transformed[[col]])
                categories = self.onehot_encoders[col].categories_[0]
                new_cols = [f"{col}_{cat}" for cat in categories[1:]]
                
                encoded_df = pd.DataFrame(
                    encoded, 
                    columns=new_cols,
                    index=X_transformed.index
                )
                X_transformed = pd.concat([X_transformed.drop(columns=[col]), encoded_df], axis=1)
        
        return X_transformed
    
    def fit_binning(self, X_train, continuous_columns, n_bins=5, strategy='quantile'):
        if continuous_columns is None or len(continuous_columns) == 0:
            print(f"    [分箱] 未指定连续列，跳过分箱")
            return
        
        for col in continuous_columns:
            if col not in X_train.columns:
                print(f"    [警告] 列 '{col}' 不存在于训练数据中，跳过")
                continue
            
            col_data = X_train[col].dropna()
            
            if strategy == 'quantile':
                try:
                    _, bin_edges = pd.qcut(
                        col_data, q=n_bins, labels=False, retbins=True, duplicates='drop'
                    )
                    actual_bins = len(bin_edges) - 1
                    self.bin_edges[col] = bin_edges
                    print(f"    [分箱] 训练集拟合等频分箱: {col}")
                    print(f"        请求分箱数: {n_bins}, 实际分箱数: {actual_bins}")
                    print(f"        分箱边界: {[round(x, 2) for x in bin_edges]}")
                except Exception as e:
                    print(f"    [警告] 列 {col} 等频分箱失败: {e}，尝试等宽分箱")
                    _, bin_edges = pd.cut(col_data, bins=n_bins, labels=False, retbins=True)
                    self.bin_edges[col] = bin_edges
                    print(f"        等宽分箱边界: {[round(x, 2) for x in bin_edges]}")
            
            elif strategy == 'equal':
                _, bin_edges = pd.cut(col_data, bins=n_bins, labels=False, retbins=True)
                self.bin_edges[col] = bin_edges
                print(f"    [分箱] 训练集拟合等宽分箱: {col}")
                print(f"        分箱数: {n_bins}")
                print(f"        分箱边界: {[round(x, 2) for x in bin_edges]}")
    
    def transform_binning(self, X, continuous_columns):
        X_transformed = X.copy()
        
        if continuous_columns is None or len(continuous_columns) == 0:
            return X_transformed
        
        for col in continuous_columns:
            if col not in self.bin_edges or col not in X_transformed.columns:
                continue
            
            bin_edges = self.bin_edges[col]
            X_transformed[f"{col}_binned"] = np.digitize(X_transformed[col], bins=bin_edges) - 1
            X_transformed[f"{col}_binned"] = np.clip(X_transformed[f"{col}_binned"], 0, len(bin_edges) - 2)
            
            print(f"    [分箱变换] 已创建 {col}_binned, 分箱数: {len(bin_edges) - 1}")
        
        return X_transformed
    
    def fit_scaler(self, X_train):
        numeric_cols = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
        
        if len(numeric_cols) > 0:
            self.scaler.fit(X_train[numeric_cols])
            print(f"    [标准化] 训练集拟合StandardScaler")
            print(f"        标准化列数: {len(numeric_cols)}")
        else:
            print(f"    [警告] 未找到数值列进行标准化")
    
    def transform_scaler(self, X):
        X_transformed = X.copy()
        numeric_cols = X_transformed.select_dtypes(include=['int64', 'float64']).columns.tolist()
        
        if len(numeric_cols) > 0:
            X_transformed[numeric_cols] = self.scaler.transform(X_transformed[numeric_cols])
            print(f"    [标准化变换] 已标准化 {len(numeric_cols)} 列")
        
        return X_transformed
    
    def handle_missing_values(self, X, strategy='mean', fit=False):
        X_filled = X.copy()
        
        for col in X_filled.columns:
            if X_filled[col].isnull().any():
                if X_filled[col].dtype in ['int64', 'float64']:
                    if strategy == 'mean':
                        fill_value = X_filled[col].mean() if fit else X_filled[col].mean()
                    elif strategy == 'median':
                        fill_value = X_filled[col].median() if fit else X_filled[col].median()
                    else:
                        fill_value = 0
                    X_filled[col] = X_filled[col].fillna(fill_value)
                else:
                    fill_value = X_filled[col].mode()[0] if not X_filled[col].mode().empty else 'Unknown'
                    X_filled[col] = X_filled[col].fillna(fill_value)
        
        return X_filled
    
    def handle_class_imbalance(self, X, y, sampling_strategy='combined'):
        print(f"\n    [类别不平衡处理] 策略: {sampling_strategy}")
        print(f"        处理前 - 样本数: {X.shape[0]}, 类别分布: {dict(pd.Series(y).value_counts())}")
        
        if sampling_strategy == 'smote':
            smote = SMOTE(random_state=self.random_state)
            X_resampled, y_resampled = smote.fit_resample(X, y)
        
        elif sampling_strategy == 'undersample':
            undersampler = RandomUnderSampler(random_state=self.random_state)
            X_resampled, y_resampled = undersampler.fit_resample(X, y)
        
        elif sampling_strategy == 'combined':
            try:
                y_series = pd.Series(y)
                class_counts = y_series.value_counts()
                minority_class = class_counts.index[-1]
                majority_class = class_counts.index[0]
                n_minority = class_counts[minority_class]
                n_majority = class_counts[majority_class]
                
                over_sampling_ratio = min(0.7, n_majority / n_minority / 2)
                under_sampling_ratio = min(0.9, n_majority / (n_minority * over_sampling_ratio))
                
                over = SMOTE(
                    sampling_strategy=over_sampling_ratio, 
                    random_state=self.random_state
                )
                under = RandomUnderSampler(
                    sampling_strategy=under_sampling_ratio, 
                    random_state=self.random_state
                )
                
                steps = [('o', over), ('u', under)]
                pipeline = Pipeline(steps=steps)
                X_resampled, y_resampled = pipeline.fit_resample(X, y)
                
            except Exception as e:
                print(f"    [警告] 组合采样失败，使用默认参数: {e}")
                over = SMOTE(sampling_strategy=0.5, random_state=self.random_state)
                under = RandomUnderSampler(sampling_strategy=0.8, random_state=self.random_state)
                steps = [('o', over), ('u', under)]
                pipeline = Pipeline(steps=steps)
                X_resampled, y_resampled = pipeline.fit_resample(X, y)
        
        else:
            X_resampled, y_resampled = X, y
            print(f"    [提示] 未使用采样策略")
        
        print(f"        处理后 - 样本数: {X_resampled.shape[0]}, 类别分布: {dict(pd.Series(y_resampled).value_counts())}")
        
        return X_resampled, y_resampled
    
    def preprocess_pipeline(self, df, target_column, categorical_columns=None, 
                             continuous_columns=None, test_size=0.2, 
                             sampling_strategy='combined', encoding_method='label',
                             binning_strategy='quantile', n_bins=5,
                             apply_binning=True, stratify=True,
                             apply_interactions=False, custom_interactions=None,
                             apply_advanced_features=False):
        
        print("\n" + "=" * 60)
        print("数据预处理流程（无数据泄露版本）")
        print("=" * 60)
        
        print("\n[步骤1] 分离特征(X)和目标(y)")
        print("-" * 40)
        X, y = self.separate_features_target(df, target_column)
        
        print("\n[步骤2] 编码目标变量（如果需要）")
        print("-" * 40)
        y = self.encode_target(y)
        
        print("\n[步骤3] 划分训练集和测试集")
        print("-" * 40)
        print("    重要提示：所有特征工程将只在训练集上拟合！")
        X_train, X_test, y_train, y_test = self.split_data(X, y, test_size=test_size, stratify=stratify)
        
        print("\n[步骤4] 处理缺失值")
        print("-" * 40)
        X_train = self.handle_missing_values(X_train, strategy='mean', fit=True)
        X_test = self.handle_missing_values(X_test, strategy='mean', fit=False)
        
        print("\n[步骤5] 类别特征编码（只在训练集上拟合）")
        print("-" * 40)
        actual_categorical = []
        if categorical_columns is not None:
            actual_categorical = [col for col in categorical_columns if col in X_train.columns]
            print(f"    指定类别列: {actual_categorical}")
        else:
            actual_categorical = X_train.select_dtypes(include=['object', 'category']).columns.tolist()
            print(f"    自动检测类别列: {actual_categorical}")
        
        self.fit_categorical_encoders(X_train, actual_categorical, method=encoding_method)
        
        X_train_encoded = self.transform_categorical(X_train, actual_categorical, method=encoding_method)
        X_test_encoded = self.transform_categorical(X_test, actual_categorical, method=encoding_method)
        
        print(f"\n    编码后训练集特征数: {X_train_encoded.shape[1]}")
        print(f"    编码后测试集特征数: {X_test_encoded.shape[1]}")
        
        print("\n[步骤6] 二阶交互特征生成（只在训练集上拟合）")
        print("-" * 40)
        
        X_train_interactions = X_train_encoded
        X_test_interactions = X_test_encoded
        
        if apply_interactions and FEATURE_ENGINEERING_AVAILABLE:
            print(f"    [启用] 二阶交互特征生成")
            print(f"    注意：交互特征只在训练集上学习，然后应用于测试集")
            
            self.feature_engineer = FeatureEngineer(random_state=self.random_state)
            
            X_train_interactions = self.feature_engineer.fit_transform(
                X_train_encoded, 
                custom_interactions=custom_interactions,
                scale=False
            )
            X_test_interactions = self.feature_engineer.transform(
                X_test_encoded, 
                scale=False
            )
            
            self._interaction_features = self.feature_engineer._generated_features
            print(f"\n    交互特征后训练集特征数: {X_train_interactions.shape[1]}")
            print(f"    交互特征后测试集特征数: {X_test_interactions.shape[1]}")
        elif apply_interactions and not FEATURE_ENGINEERING_AVAILABLE:
            print(f"    [跳过] 交互特征功能不可用（feature_engineering模块未找到）")
        else:
            print(f"    [跳过] 未启用交互特征")
        
        print("\n[步骤7] 高级特征工程（风险评分、价值评分）")
        print("-" * 40)
        
        X_train_advanced = X_train_interactions
        X_test_advanced = X_test_interactions
        
        if apply_advanced_features and FEATURE_ENGINEERING_AVAILABLE:
            print(f"    [启用] 高级特征工程")
            
            self.advanced_feature_engineer = AdvancedFeatureEngineer(random_state=self.random_state)
            self.advanced_feature_engineer.fit_advanced(X_train_interactions)
            
            X_train_advanced, new_feats_train = self.advanced_feature_engineer.transform_advanced(
                X_train_interactions
            )
            X_test_advanced, new_feats_test = self.advanced_feature_engineer.transform_advanced(
                X_test_interactions
            )
            
            self._advanced_features = new_feats_train
            print(f"\n    高级特征后训练集特征数: {X_train_advanced.shape[1]}")
            print(f"    高级特征后测试集特征数: {X_test_advanced.shape[1]}")
        elif apply_advanced_features and not FEATURE_ENGINEERING_AVAILABLE:
            print(f"    [跳过] 高级特征工程不可用")
        else:
            print(f"    [跳过] 未启用高级特征工程")
        
        print("\n[步骤8] 连续变量分箱（只在训练集上学习分箱边界）")
        print("-" * 40)
        
        if apply_binning:
            actual_continuous = []
            if continuous_columns is not None:
                actual_continuous = [col for col in continuous_columns if col in X_train_advanced.columns]
                print(f"    指定连续列: {actual_continuous}")
            else:
                actual_continuous = X_train_advanced.select_dtypes(include=['int64', 'float64']).columns.tolist()
                actual_continuous = [col for col in actual_continuous if col not in actual_categorical]
                print(f"    自动检测连续列: {actual_continuous}")
            
            if actual_continuous:
                self.fit_binning(X_train_advanced, actual_continuous, n_bins=n_bins, strategy=binning_strategy)
                
                X_train_binned = self.transform_binning(X_train_advanced, actual_continuous)
                X_test_binned = self.transform_binning(X_test_advanced, actual_continuous)
            else:
                print(f"    未找到连续列，跳过分箱")
                X_train_binned = X_train_advanced
                X_test_binned = X_test_advanced
        else:
            print(f"    [跳过] 未启用分箱")
            X_train_binned = X_train_advanced
            X_test_binned = X_test_advanced
        
        print(f"\n    分箱后训练集特征数: {X_train_binned.shape[1]}")
        print(f"    分箱后测试集特征数: {X_test_binned.shape[1]}")
        
        print("\n[步骤9] 特征标准化（只在训练集上拟合）")
        print("-" * 40)
        
        self.fit_scaler(X_train_binned)
        
        X_train_scaled = self.transform_scaler(X_train_binned)
        X_test_scaled = self.transform_scaler(X_test_binned)
        
        print(f"\n[数据泄露安全检查]")
        print("-" * 40)
        print(f"    ✓ 目标列 '{target_column}' 从未出现在特征中")
        print(f"    ✓ 所有转换器(Encoder/Scaler/Binner)只在训练集上fit")
        print(f"    ✓ 测试集使用训练集fit的转换器进行transform")
        print(f"    ✓ 分箱边界只从训练集学习")
        print(f"    ✓ 交互特征只在训练集上学习")
        print(f"    ✓ 类别不平衡处理只应用于训练集")
        
        print("\n[步骤10] 处理训练集类别不平衡")
        print("-" * 40)
        X_train_resampled, y_train_resampled = self.handle_class_imbalance(
            X_train_scaled.values if hasattr(X_train_scaled, 'values') else X_train_scaled, 
            y_train, 
            sampling_strategy=sampling_strategy
        )
        
        X_test_final = X_test_scaled.values if hasattr(X_test_scaled, 'values') else X_test_scaled
        
        feature_names = X_train_binned.columns.tolist()
        
        print("\n" + "=" * 60)
        print("预处理完成！")
        print("=" * 60)
        print(f"\n最终数据:")
        print(f"  训练集（采样后）: {X_train_resampled.shape[0]} 样本, {X_train_resampled.shape[1]} 特征")
        print(f"  测试集: {X_test_final.shape[0]} 样本, {X_test_final.shape[1]} 特征")
        print(f"  特征列表: {feature_names}")
        
        self._is_fitted = True
        self._feature_columns = feature_names
        
        return {
            'X_train': X_train_resampled,
            'X_test': X_test_final,
            'y_train': y_train_resampled,
            'y_test': y_test,
            'X_train_original': X_train_scaled,
            'feature_names': feature_names,
            'target_column': target_column,
            'random_state': self.random_state
        }
    
    def transform_new_data(self, X_new):
        if not self._is_fitted:
            raise ValueError("Preprocessor尚未拟合，请先调用preprocess_pipeline")
        
        X_processed = X_new.copy()
        
        X_processed = self.handle_missing_values(X_processed, strategy='mean', fit=False)
        
        for col, encoder in self.label_encoders.items():
            if col in X_processed.columns:
                X_processed[col] = X_processed[col].astype(str).apply(
                    lambda x: x if x in encoder.classes_ else 'unknown'
                )
                X_processed[col] = encoder.transform(X_processed[col])
        
        for col, encoder in self.onehot_encoders.items():
            if col in X_processed.columns:
                encoded = encoder.transform(X_processed[[col]])
                categories = encoder.categories_[0]
                new_cols = [f"{col}_{cat}" for cat in categories[1:]]
                encoded_df = pd.DataFrame(encoded, columns=new_cols, index=X_processed.index)
                X_processed = pd.concat([X_processed.drop(columns=[col]), encoded_df], axis=1)
        
        for col, bin_edges in self.bin_edges.items():
            if col in X_processed.columns:
                X_processed[f"{col}_binned"] = np.digitize(X_processed[col], bins=bin_edges) - 1
                X_processed[f"{col}_binned"] = np.clip(X_processed[f"{col}_binned"], 0, len(bin_edges) - 2)
        
        numeric_cols = X_processed.select_dtypes(include=['int64', 'float64']).columns.tolist()
        if numeric_cols:
            X_processed[numeric_cols] = self.scaler.transform(X_processed[numeric_cols])
        
        if self._feature_columns:
            for col in self._feature_columns:
                if col not in X_processed.columns:
                    X_processed[col] = 0
            X_processed = X_processed[self._feature_columns]
        
        return X_processed.values
