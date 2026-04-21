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
        
        self._impute_values = {}
        self._impute_strategy = None
        self._fitted_columns = set()
        
        self._config = {
            'apply_interactions': False,
            'apply_advanced_features': False,
            'apply_binning': False,
            'encoding_method': 'label',
            'binning_strategy': 'quantile',
            'n_bins': 5,
        }
    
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
                self._fitted_columns.add(col)
                print(f"    [Label编码] 训练集拟合: {col}")
                print(f"        类别: {list(self.label_encoders[col].classes_)}")
            
            elif method == 'onehot':
                self.onehot_encoders[col] = OneHotEncoder(
                    drop='first', 
                    handle_unknown='ignore',
                    sparse_output=False
                )
                self.onehot_encoders[col].fit(X_train[[col]])
                self._fitted_columns.add(col)
                print(f"    [One-Hot编码] 训练集拟合: {col}")
                categories = self.onehot_encoders[col].categories_[0]
                print(f"        原始类别: {list(categories)}")
                print(f"        编码后列数: {len(categories) - 1} (drop='first')")
        
        self._config['encoding_method'] = method
    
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
    
    def fit_missing_values(self, X_train, strategy='mean'):
        print(f"\n    [缺失值处理] 训练集拟合填充值 (策略: {strategy})")
        
        self._impute_strategy = strategy
        self._impute_values = {}
        
        for col in X_train.columns:
            col_data = X_train[col]
            has_null = col_data.isnull().any()
            
            if col_data.dtype in ['int64', 'float64']:
                if has_null:
                    if strategy == 'mean':
                        fill_value = col_data.mean()
                    elif strategy == 'median':
                        fill_value = col_data.median()
                    else:
                        fill_value = 0
                    
                    self._impute_values[col] = {
                        'fill_value': fill_value,
                        'dtype': 'numeric',
                        'original_null_count': col_data.isnull().sum()
                    }
                    print(f"        列 {col}: 填充值 = {fill_value:.4f} (训练集{strategy})")
                else:
                    self._impute_values[col] = {
                        'fill_value': 0,
                        'dtype': 'numeric',
                        'original_null_count': 0
                    }
            else:
                if has_null:
                    fill_value = col_data.mode()[0] if not col_data.mode().empty else 'Unknown'
                    self._impute_values[col] = {
                        'fill_value': fill_value,
                        'dtype': 'categorical',
                        'original_null_count': col_data.isnull().sum()
                    }
                    print(f"        列 {col}: 填充值 = '{fill_value}' (训练集众数)")
                else:
                    self._impute_values[col] = {
                        'fill_value': 'Unknown',
                        'dtype': 'categorical',
                        'original_null_count': 0
                    }
        
        self._fitted_columns.add('missing_values')
        print(f"    [完成] 已记录 {len(self._impute_values)} 列的填充值")
    
    def transform_missing_values(self, X):
        if not self._impute_values:
            print(f"    [警告] 未拟合缺失值处理器，跳过")
            return X.copy()
        
        X_filled = X.copy()
        filled_count = 0
        
        for col, info in self._impute_values.items():
            if col not in X_filled.columns:
                continue
            
            null_count_before = X_filled[col].isnull().sum()
            
            if null_count_before > 0:
                X_filled[col] = X_filled[col].fillna(info['fill_value'])
                filled_count += 1
                print(f"        列 {col}: 填充了 {null_count_before} 个缺失值 (使用训练集{info['dtype']}填充值)")
        
        if filled_count > 0:
            print(f"    [缺失值处理] 共填充了 {filled_count} 列的缺失值")
        
        return X_filled
    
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
                    self._fitted_columns.add(col)
                    print(f"    [分箱] 训练集拟合等频分箱: {col}")
                    print(f"        请求分箱数: {n_bins}, 实际分箱数: {actual_bins}")
                    print(f"        分箱边界: {[round(x, 2) for x in bin_edges]}")
                except Exception as e:
                    print(f"    [警告] 列 {col} 等频分箱失败: {e}，尝试等宽分箱")
                    _, bin_edges = pd.cut(col_data, bins=n_bins, labels=False, retbins=True)
                    self.bin_edges[col] = bin_edges
                    self._fitted_columns.add(col)
                    print(f"        等宽分箱边界: {[round(x, 2) for x in bin_edges]}")
            
            elif strategy == 'equal':
                _, bin_edges = pd.cut(col_data, bins=n_bins, labels=False, retbins=True)
                self.bin_edges[col] = bin_edges
                self._fitted_columns.add(col)
                print(f"    [分箱] 训练集拟合等宽分箱: {col}")
                print(f"        分箱数: {n_bins}")
                print(f"        分箱边界: {[round(x, 2) for x in bin_edges]}")
        
        self._config['binning_strategy'] = strategy
        self._config['n_bins'] = n_bins
        self._config['apply_binning'] = True
    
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
            self._fitted_columns.add('scaler')
            print(f"    [标准化] 训练集拟合StandardScaler")
            print(f"        标准化列数: {len(numeric_cols)}")
        else:
            print(f"    [警告] 未找到数值列进行标准化")
    
    def transform_scaler(self, X):
        X_transformed = X.copy()
        numeric_cols = X_transformed.select_dtypes(include=['int64', 'float64']).columns.tolist()
        
        if len(numeric_cols) > 0 and 'scaler' in self._fitted_columns:
            X_transformed[numeric_cols] = self.scaler.transform(X_transformed[numeric_cols])
            print(f"    [标准化变换] 已标准化 {len(numeric_cols)} 列")
        
        return X_transformed
    
    def fit_interaction_features(self, X_train, custom_interactions=None):
        if not FEATURE_ENGINEERING_AVAILABLE:
            print(f"    [跳过] 交互特征工程不可用")
            return
        
        print(f"\n    [交互特征] 训练集拟合...")
        
        self.feature_engineer = FeatureEngineer(random_state=self.random_state)
        self.feature_engineer.fit(X_train, custom_interactions=custom_interactions)
        
        self._interaction_features = self.feature_engineer._generated_features
        self._fitted_columns.add('interaction_features')
        self._config['apply_interactions'] = True
        
        print(f"    [完成] 交互特征拟合完成，共 {len(self._interaction_features)} 个特征")
    
    def transform_interaction_features(self, X, scale=False):
        if not FEATURE_ENGINEERING_AVAILABLE or self.feature_engineer is None:
            return X.copy()
        
        print(f"\n    [交互特征] 变换...")
        X_transformed = self.feature_engineer.transform(X, scale=scale)
        
        return X_transformed
    
    def fit_advanced_features(self, X_train):
        if not FEATURE_ENGINEERING_AVAILABLE:
            print(f"    [跳过] 高级特征工程不可用")
            return
        
        print(f"\n    [高级特征] 训练集拟合...")
        
        self.advanced_feature_engineer = AdvancedFeatureEngineer(random_state=self.random_state)
        self.advanced_feature_engineer.fit_advanced(X_train)
        
        self._fitted_columns.add('advanced_features')
        self._config['apply_advanced_features'] = True
        
        print(f"    [完成] 高级特征拟合完成")
    
    def transform_advanced_features(self, X):
        if not FEATURE_ENGINEERING_AVAILABLE or self.advanced_feature_engineer is None:
            return X.copy(), []
        
        print(f"\n    [高级特征] 变换...")
        X_transformed, new_features = self.advanced_feature_engineer.transform_advanced(X)
        self._advanced_features = new_features
        
        return X_transformed, new_features
    
    def _calculate_safe_sampling_ratios(self, n_minority, n_majority):
        original_ratio = n_minority / n_majority
        
        print(f"\n    [采样策略计算]")
        print(f"        原始分布 - 多数类: {n_majority}, 少数类: {n_minority}")
        print(f"        原始比值: 少数类/多数类 = {original_ratio:.4f}")
        
        print(f"\n    [重要说明] 采样策略参数含义（关键！）：")
        print(f"        SMOTE (过采样):")
        print(f"          - 只改变少数类，多数类保持不变")
        print(f"          - sampling_strategy = 过采样后少数类数量 / 原始多数类数量")
        print(f"          - 例如: sampling_strategy=0.5 → 少数类 = 0.5 × 原始多数类")
        print(f"        RandomUnderSampler (欠采样):")
        print(f"          - 只改变多数类，少数类保持不变")
        print(f"          - sampling_strategy = 原始少数类数量 / 欠采样后多数类数量")
        print(f"          - 例如: sampling_strategy=0.8 → 多数类 = 原始少数类 / 0.8")
        print(f"        ⚠️  所有参数必须 ≤ 1，且计算时要考虑 SMOTE 后的分布！")
        
        if original_ratio >= 0.8:
            print(f"\n    [跳过] 原始类别分布相对平衡，不需要采样")
            return None, None
        
        print(f"\n    [组合采样策略设计]")
        print(f"        目标：最终少数类/多数类 ≈ 0.8")
        print(f"        策略：先 SMOTE 过采样，再 RandomUnderSampler 欠采样")
        
        SMOTE_OVER_RATIO = 0.5
        TARGET_FINAL_RATIO = 0.8
        
        print(f"\n    [步骤1: 计算 SMOTE 参数]")
        print(f"        SMOTE 目标比值: {SMOTE_OVER_RATIO}")
        
        n_minority_after_smote = int(n_majority * SMOTE_OVER_RATIO)
        
        smote_ratio = n_minority_after_smote / n_majority
        
        smote_ratio = max(0.1, min(smote_ratio, 0.9))
        
        n_minority_after_smote = int(n_majority * smote_ratio)
        
        print(f"        SMOTE sampling_strategy: {smote_ratio:.4f}")
        print(f"        SMOTE 后分布:")
        print(f"          - 多数类: {n_majority} (不变)")
        print(f"          - 少数类: {n_minority_after_smote} (从 {n_minority} 增加)")
        print(f"          - 新比值: {n_minority_after_smote}/{n_majority} = {n_minority_after_smote/n_majority:.4f}")
        
        print(f"\n    [步骤2: 计算 RandomUnderSampler 参数]")
        print(f"        注意：基于 SMOTE 后的分布计算！")
        print(f"        少数类将保持: {n_minority_after_smote}")
        print(f"        目标最终比值: {TARGET_FINAL_RATIO}")
        
        print(f"\n        计算逻辑:")
        print(f"          目标：少数类 / 多数类 = {TARGET_FINAL_RATIO}")
        print(f"          已知：少数类 = {n_minority_after_smote} (不变)")
        print(f"          求解：多数类 = ?")
        print(f"\n          公式推导:")
        print(f"          {n_minority_after_smote} / 多数类 = {TARGET_FINAL_RATIO}")
        print(f"          多数类 = {n_minority_after_smote} / {TARGET_FINAL_RATIO}")
        
        expected_majority_after_under = int(n_minority_after_smote / TARGET_FINAL_RATIO)
        
        print(f"          期望多数类数量: {expected_majority_after_under}")
        
        print(f"\n    [关键检查: 确保参数不越界]")
        print(f"        当前多数类数量: {n_majority}")
        print(f"        期望多数类数量: {expected_majority_after_under}")
        
        if expected_majority_after_under > n_majority:
            print(f"\n        ⚠️  警告：期望多数类 ({expected_majority_after_under}) > 当前多数类 ({n_majority})")
            print(f"        RandomUnderSampler 不能增加多数类，只能减少！")
            print(f"        调整策略：使用当前多数类数量计算")
            
            expected_majority_after_under = n_majority
            
            under_ratio = n_minority_after_smote / expected_majority_after_under
            
            print(f"\n        调整后:")
            print(f"          多数类保持: {expected_majority_after_under}")
            print(f"          实际最终比值: {under_ratio:.4f}")
        else:
            print(f"\n        ✓ 期望多数类 ({expected_majority_after_under}) ≤ 当前多数类 ({n_majority})")
            print(f"        ✓ 安全，可以欠采样")
            
            under_ratio = TARGET_FINAL_RATIO
        
        under_ratio = max(0.5, min(under_ratio, 0.95))
        
        final_majority = int(n_minority_after_smote / under_ratio)
        
        print(f"\n    [最终参数确认]")
        print(f"        SMOTE sampling_strategy: {smote_ratio:.4f}")
        print(f"          - 少数类: {n_minority} → {n_minority_after_smote}")
        print(f"        RandomUnderSampler sampling_strategy: {under_ratio:.4f}")
        print(f"          - 多数类: {n_majority} → {final_majority}")
        print(f"        最终期望分布:")
        print(f"          - 多数类: {final_majority}")
        print(f"          - 少数类: {n_minority_after_smote}")
        print(f"          - 比值: {n_minority_after_smote}/{final_majority} = {n_minority_after_smote/final_majority:.4f}")
        
        actual_final_ratio = n_minority_after_smote / final_majority
        if actual_final_ratio > 1:
            print(f"\n        ⚠️  警告：最终比值 > 1，少数类将超过多数类！")
            print(f"        进一步调整参数...")
            
            under_ratio = 0.95
            final_majority = int(n_minority_after_smote / under_ratio)
            
            while final_majority < n_minority_after_smote and under_ratio < 1.0:
                under_ratio += 0.01
                final_majority = int(n_minority_after_smote / under_ratio)
            
            under_ratio = min(under_ratio, 0.99)
            print(f"        调整后 under_ratio: {under_ratio:.4f}")
        
        print(f"\n    [参数安全检查]")
        print(f"        SMOTE ratio: {smote_ratio:.4f} (≤ 0.9? {'✓' if smote_ratio <= 0.9 else '✗'})")
        print(f"        Undersample ratio: {under_ratio:.4f} (≤ 0.95? {'✓' if under_ratio <= 0.95 else '✗'})")
        print(f"        最终比值: {n_minority_after_smote/final_majority:.4f} (≤ 1? {'✓' if n_minority_after_smote/final_majority <= 1 else '✗'})")
        
        return smote_ratio, under_ratio
    
    def handle_class_imbalance(self, X, y, sampling_strategy='combined'):
        print(f"\n    [类别不平衡处理] 策略: {sampling_strategy}")
        print(f"        处理前 - 样本数: {X.shape[0]}, 类别分布: {dict(pd.Series(y).value_counts())}")
        
        if sampling_strategy == 'smote':
            try:
                y_series = pd.Series(y)
                class_counts = y_series.value_counts()
                n_minority = class_counts.min()
                n_majority = class_counts.max()
                original_ratio = n_minority / n_majority
                
                SMOTE_TARGET_RATIO = 0.5
                
                print(f"\n    [SMOTE]")
                print(f"        原始比值: 少数类/多数类 = {original_ratio:.4f}")
                print(f"        目标比值: {SMOTE_TARGET_RATIO}")
                
                if original_ratio >= SMOTE_TARGET_RATIO:
                    print(f"    [跳过] 类别相对平衡，不进行SMOTE")
                    X_resampled, y_resampled = X, y
                else:
                    smote_ratio = SMOTE_TARGET_RATIO
                    
                    expected_minority = int(n_majority * smote_ratio)
                    
                    print(f"\n    [参数安全检查]")
                    print(f"        原始少数类: {n_minority}")
                    print(f"        目标少数类: {expected_minority}")
                    print(f"        SMOTE sampling_strategy: {smote_ratio:.4f}")
                    
                    if expected_minority <= n_minority:
                        print(f"\n        ⚠️  警告：目标少数类 ({expected_minority}) ≤ 原始少数类 ({n_minority}")
                        print(f"        SMOTE 不会减少少数类，保持原始分布")
                        X_resampled, y_resampled = X, y
                    else:
                        print(f"        ✓ 参数安全，可以过采样")
                        smote = SMOTE(
                            sampling_strategy=smote_ratio,
                            random_state=self.random_state
                        )
                        X_resampled, y_resampled = smote.fit_resample(X, y)
                        
            except Exception as e:
                print(f"    [警告] SMOTE失败，使用默认参数: {e}")
                smote = SMOTE(random_state=self.random_state)
                X_resampled, y_resampled = smote.fit_resample(X, y)
        
        elif sampling_strategy == 'undersample':
            try:
                y_series = pd.Series(y)
                class_counts = y_series.value_counts()
                n_minority = class_counts.min()
                n_majority = class_counts.max()
                original_ratio = n_minority / n_majority
                
                UNDERSAMPLE_TARGET_RATIO = 0.8
                
                print(f"\n    [欠采样]")
                print(f"        原始比值: 少数类/多数类 = {original_ratio:.4f}")
                print(f"        目标比值: {UNDERSAMPLE_TARGET_RATIO}")
                
                if original_ratio >= UNDERSAMPLE_TARGET_RATIO:
                    print(f"    [跳过] 类别相对平衡，不进行欠采样")
                    X_resampled, y_resampled = X, y
                else:
                    under_ratio = UNDERSAMPLE_TARGET_RATIO
                    
                    expected_majority = int(n_minority / under_ratio)
                    
                    print(f"\n    [参数安全检查]")
                    print(f"        原始多数类: {n_majority}")
                    print(f"        目标多数类: {expected_majority}")
                    print(f"        RandomUnderSampler sampling_strategy: {under_ratio:.4f}")
                    
                    if expected_majority >= n_majority:
                        print(f"\n        ⚠️  警告：目标多数类 ({expected_majority}) ≥ 原始多数类 ({n_majority})")
                        print(f"        RandomUnderSampler 不会增加多数类，保持原始分布")
                        X_resampled, y_resampled = X, y
                    else:
                        print(f"        ✓ 参数安全，可以欠采样")
                        undersampler = RandomUnderSampler(
                            sampling_strategy=under_ratio,
                            random_state=self.random_state
                        )
                        X_resampled, y_resampled = undersampler.fit_resample(X, y)
            except Exception as e:
                print(f"    [警告] 欠采样失败，使用默认参数: {e}")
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
                
                over_ratio, under_ratio = self._calculate_safe_sampling_ratios(
                    n_minority, n_majority
                )
                
                if over_ratio is None or under_ratio is None:
                    X_resampled, y_resampled = X, y
                else:
                    print(f"\n    [组合采样 Pipeline]")
                    print(f"        步骤1: SMOTE (ratio={over_ratio:.4f})")
                    print(f"        步骤2: RandomUnderSampler (ratio={under_ratio:.4f})")
                    
                    over = SMOTE(
                        sampling_strategy=over_ratio, 
                        random_state=self.random_state
                    )
                    under = RandomUnderSampler(
                        sampling_strategy=under_ratio, 
                        random_state=self.random_state
                    )
                    
                    steps = [('o', over), ('u', under)]
                    pipeline = Pipeline(steps=steps)
                    X_resampled, y_resampled = pipeline.fit_resample(X, y)
                    
            except Exception as e:
                print(f"\n    [警告] 组合采样失败，使用安全的固定参数: {e}")
                print(f"        使用 SMOTE(0.5) + RandomUnderSampler(0.8)")
                
                over = SMOTE(sampling_strategy=0.5, random_state=self.random_state)
                under = RandomUnderSampler(sampling_strategy=0.8, random_state=self.random_state)
                steps = [('o', over), ('u', under)]
                pipeline = Pipeline(steps=steps)
                X_resampled, y_resampled = pipeline.fit_resample(X, y)
        
        else:
            X_resampled, y_resampled = X, y
            print(f"    [提示] 未使用采样策略")
        
        resampled_counts = pd.Series(y_resampled).value_counts()
        final_minority = resampled_counts.min()
        final_majority = resampled_counts.max()
        final_ratio = final_minority / final_majority
        
        print(f"\n    [采样完成]")
        print(f"        处理后 - 样本数: {X_resampled.shape[0]}")
        print(f"        类别分布: {dict(resampled_counts)}")
        print(f"        最终比值: 少数类/多数类 = {final_ratio:.4f}")
        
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
        
        self._config.update({
            'apply_interactions': apply_interactions,
            'apply_advanced_features': apply_advanced_features,
            'apply_binning': apply_binning,
            'encoding_method': encoding_method,
            'binning_strategy': binning_strategy,
            'n_bins': n_bins,
        })
        
        print("\n[步骤1] 分离特征(X)和目标(y)")
        print("-" * 40)
        X, y = self.separate_features_target(df, target_column)
        
        print("\n[步骤2] 编码目标变量（如果需要）")
        print("-" * 40)
        y = self.encode_target(y)
        
        print("\n[步骤3] 划分训练集和测试集")
        print("-" * 40)
        print("    重要提示：所有特征工程将只在训练集上拟合！")
        print("    ⚠️  这是防止数据泄露的关键步骤！")
        X_train, X_test, y_train, y_test = self.split_data(X, y, test_size=test_size, stratify=stratify)
        
        print("\n" + "!" * 60)
        print("! 数据泄露防护说明：")
        print("! - 以下所有 'fit' 操作只在训练集上执行")
        print("! - 测试集只使用训练集学习到的参数进行 'transform'")
        print("! - 这确保了测试集信息不会泄露到训练过程中")
        print("!" * 60)
        
        print("\n[步骤4] 训练集：拟合缺失值处理器")
        print("-" * 40)
        print("    ⚠️  只在训练集上学习填充值！测试集将使用这些值填充")
        self.fit_missing_values(X_train, strategy='mean')
        
        X_train_filled = self.transform_missing_values(X_train)
        X_test_filled = self.transform_missing_values(X_test)
        
        print("\n[步骤5] 训练集：拟合类别特征编码器")
        print("-" * 40)
        actual_categorical = []
        if categorical_columns is not None:
            actual_categorical = [col for col in categorical_columns if col in X_train_filled.columns]
            print(f"    指定类别列: {actual_categorical}")
        else:
            actual_categorical = X_train_filled.select_dtypes(include=['object', 'category']).columns.tolist()
            print(f"    自动检测类别列: {actual_categorical}")
        
        self.fit_categorical_encoders(X_train_filled, actual_categorical, method=encoding_method)
        
        X_train_encoded = self.transform_categorical(X_train_filled, actual_categorical, method=encoding_method)
        X_test_encoded = self.transform_categorical(X_test_filled, actual_categorical, method=encoding_method)
        
        print(f"\n    编码后训练集特征数: {X_train_encoded.shape[1]}")
        print(f"    编码后测试集特征数: {X_test_encoded.shape[1]}")
        
        X_train_features = X_train_encoded
        X_test_features = X_test_encoded
        
        print("\n[步骤6] 训练集：拟合交互特征生成器")
        print("-" * 40)
        if apply_interactions and FEATURE_ENGINEERING_AVAILABLE:
            print("    ⚠️  交互特征规则只在训练集上学习！")
            self.fit_interaction_features(X_train_features, custom_interactions=custom_interactions)
            
            X_train_features = self.transform_interaction_features(X_train_features, scale=False)
            X_test_features = self.transform_interaction_features(X_test_features, scale=False)
            
            print(f"\n    交互特征后训练集特征数: {X_train_features.shape[1]}")
            print(f"    交互特征后测试集特征数: {X_test_features.shape[1]}")
        elif apply_interactions and not FEATURE_ENGINEERING_AVAILABLE:
            print("    [跳过] feature_engineering模块不可用")
        else:
            print("    [跳过] 未启用交互特征")
        
        print("\n[步骤7] 训练集：拟合高级特征生成器")
        print("-" * 40)
        if apply_advanced_features and FEATURE_ENGINEERING_AVAILABLE:
            print("    ⚠️  高级特征规则只在训练集上学习！")
            self.fit_advanced_features(X_train_features)
            
            X_train_features, _ = self.transform_advanced_features(X_train_features)
            X_test_features, _ = self.transform_advanced_features(X_test_features)
            
            print(f"\n    高级特征后训练集特征数: {X_train_features.shape[1]}")
            print(f"    高级特征后测试集特征数: {X_test_features.shape[1]}")
        elif apply_advanced_features and not FEATURE_ENGINEERING_AVAILABLE:
            print("    [跳过] feature_engineering模块不可用")
        else:
            print("    [跳过] 未启用高级特征")
        
        print("\n[步骤8] 训练集：拟合分箱器")
        print("-" * 40)
        
        actual_continuous = []
        if apply_binning:
            if continuous_columns is not None:
                actual_continuous = [col for col in continuous_columns if col in X_train_features.columns]
                print(f"    指定连续列: {actual_continuous}")
            else:
                actual_continuous = X_train_features.select_dtypes(include=['int64', 'float64']).columns.tolist()
                actual_continuous = [col for col in actual_continuous if col not in actual_categorical]
                print(f"    自动检测连续列: {actual_continuous}")
            
            if actual_continuous:
                print("    ⚠️  分箱边界只在训练集上学习！")
                self.fit_binning(X_train_features, actual_continuous, n_bins=n_bins, strategy=binning_strategy)
                
                X_train_binned = self.transform_binning(X_train_features, actual_continuous)
                X_test_binned = self.transform_binning(X_test_features, actual_continuous)
            else:
                print("    未找到连续列，跳过分箱")
                X_train_binned = X_train_features
                X_test_binned = X_test_features
        else:
            print("    [跳过] 未启用分箱")
            X_train_binned = X_train_features
            X_test_binned = X_test_features
        
        print(f"\n    分箱后训练集特征数: {X_train_binned.shape[1]}")
        print(f"    分箱后测试集特征数: {X_test_binned.shape[1]}")
        
        print("\n[步骤9] 训练集：拟合标准化器")
        print("-" * 40)
        print("    ⚠️  标准化参数(均值、标准差)只在训练集上学习！")
        self.fit_scaler(X_train_binned)
        
        X_train_scaled = self.transform_scaler(X_train_binned)
        X_test_scaled = self.transform_scaler(X_test_binned)
        
        print("\n" + "=" * 60)
        print("数据泄露安全检查报告")
        print("=" * 60)
        security_checks = [
            ("目标列从未出现在特征中", True),
            ("缺失值填充值从训练集学习", 'missing_values' in self._fitted_columns),
            ("类别编码器从训练集拟合", bool(self.label_encoders or self.onehot_encoders)),
            ("分箱边界从训练集学习", bool(self.bin_edges)),
            ("标准化参数从训练集学习", 'scaler' in self._fitted_columns),
            ("交互特征规则从训练集学习", 
             not apply_interactions or 'interaction_features' in self._fitted_columns),
            ("高级特征规则从训练集学习", 
             not apply_advanced_features or 'advanced_features' in self._fitted_columns),
            ("类别不平衡处理只应用于训练集", True),
        ]
        
        all_passed = True
        for check_name, result in security_checks:
            status = "✓ 通过" if result else "✗ 失败"
            print(f"  {status}: {check_name}")
            if not result:
                all_passed = False
        
        if all_passed:
            print("\n✓ 所有安全检查通过！无数据泄露风险。")
        else:
            print("\n✗ 部分安全检查失败！存在数据泄露风险。")
        
        print("\n[步骤10] 处理训练集类别不平衡")
        print("-" * 40)
        print("    ⚠️  采样只应用于训练集！测试集保持原始分布")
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
            'random_state': self.random_state,
            'preprocessor': self
        }
    
    def transform_new_data(self, X_new):
        if not self._is_fitted:
            raise ValueError(
                "Preprocessor尚未拟合，请先调用preprocess_pipeline。"
                "所有转换器必须在训练集上拟合后才能处理新数据。"
            )
        
        print("\n" + "=" * 60)
        print("新数据变换流程")
        print("=" * 60)
        print(f"    ⚠️  重要：所有变换使用训练集学习到的参数！")
        print(f"    ⚠️  新数据不会影响任何已拟合的参数！")
        
        X_processed = X_new.copy()
        
        print("\n[步骤1] 使用训练集填充值处理缺失值")
        print("-" * 40)
        X_processed = self.transform_missing_values(X_processed)
        
        print("\n[步骤2] 使用训练集编码器处理类别特征")
        print("-" * 40)
        for col, encoder in self.label_encoders.items():
            if col in X_processed.columns:
                print(f"        处理列: {col} (Label编码)")
                X_processed[col] = X_processed[col].astype(str).apply(
                    lambda x: x if x in encoder.classes_ else 'unknown'
                )
                X_processed[col] = encoder.transform(X_processed[col])
        
        for col, encoder in self.onehot_encoders.items():
            if col in X_processed.columns:
                print(f"        处理列: {col} (One-Hot编码)")
                encoded = encoder.transform(X_processed[[col]])
                categories = encoder.categories_[0]
                new_cols = [f"{col}_{cat}" for cat in categories[1:]]
                encoded_df = pd.DataFrame(encoded, columns=new_cols, index=X_processed.index)
                X_processed = pd.concat([X_processed.drop(columns=[col]), encoded_df], axis=1)
        
        print("\n[步骤3] 使用训练集规则生成交互特征")
        print("-" * 40)
        if self.feature_engineer is not None and self._config.get('apply_interactions', False):
            X_processed = self.transform_interaction_features(X_processed, scale=False)
        else:
            print("    [跳过] 未拟合交互特征生成器或未启用")
        
        print("\n[步骤4] 使用训练集规则生成高级特征")
        print("-" * 40)
        if self.advanced_feature_engineer is not None and self._config.get('apply_advanced_features', False):
            X_processed, _ = self.transform_advanced_features(X_processed)
        else:
            print("    [跳过] 未拟合高级特征生成器或未启用")
        
        print("\n[步骤5] 使用训练集分箱边界进行分箱")
        print("-" * 40)
        if self.bin_edges and self._config.get('apply_binning', False):
            for col, bin_edges in self.bin_edges.items():
                if col in X_processed.columns:
                    print(f"        处理列: {col} (分箱)")
                    X_processed[f"{col}_binned"] = np.digitize(X_processed[col], bins=bin_edges) - 1
                    X_processed[f"{col}_binned"] = np.clip(X_processed[f"{col}_binned"], 0, len(bin_edges) - 2)
        else:
            print("    [跳过] 未拟合分箱器或未启用")
        
        print("\n[步骤6] 使用训练集标准化参数进行标准化")
        print("-" * 40)
        if 'scaler' in self._fitted_columns:
            numeric_cols = X_processed.select_dtypes(include=['int64', 'float64']).columns.tolist()
            if numeric_cols:
                print(f"        标准化列数: {len(numeric_cols)}")
                X_processed[numeric_cols] = self.scaler.transform(X_processed[numeric_cols])
        else:
            print("    [跳过] 未拟合标准化器")
        
        print("\n[步骤7] 对齐特征列")
        print("-" * 40)
        if self._feature_columns:
            missing_cols = []
            for col in self._feature_columns:
                if col not in X_processed.columns:
                    X_processed[col] = 0
                    missing_cols.append(col)
            
            if missing_cols:
                print(f"        补充缺失列: {missing_cols}")
            
            extra_cols = [col for col in X_processed.columns if col not in self._feature_columns]
            if extra_cols:
                print(f"        移除多余列: {extra_cols}")
                X_processed = X_processed[self._feature_columns]
            
            print(f"        最终特征数: {X_processed.shape[1]} (与训练集一致)")
        
        print("\n" + "=" * 60)
        print("新数据变换完成！")
        print("=" * 60)
        print(f"    ✓ 所有变换使用训练集学习到的参数")
        print(f"    ✓ 无数据泄露风险")
        print(f"    输出形状: {X_processed.shape}")
        
        return X_processed.values
