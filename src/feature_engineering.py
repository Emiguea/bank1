import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')


class FeatureEngineer:
    def __init__(self, random_state=42):
        self.random_state = random_state
        self._fitted = False
        self._interaction_specs = []
        self._scaler = StandardScaler()
        self._generated_features = []
        
        self.churn_interaction_specs = [
            {
                'name': 'Age_Balance',
                'features': ['Age', 'Balance'],
                'type': 'multiply',
                'description': '年龄 × 余额：年轻高余额客户 vs 老年高余额客户，流失行为可能不同'
            },
            {
                'name': 'IsActive_NumProducts',
                'features': ['IsActiveMember', 'NumOfProducts'],
                'type': 'multiply',
                'description': '活跃会员 × 产品数量：活跃且产品少的客户可能更容易流失'
            },
            {
                'name': 'CreditScore_Balance',
                'features': ['CreditScore', 'Balance'],
                'type': 'multiply',
                'description': '信用评分 × 余额：信用好但余额高的客户可能更稳定'
            },
            {
                'name': 'Tenure_NumProducts',
                'features': ['Tenure', 'NumOfProducts'],
                'type': 'multiply',
                'description': '任期 × 产品数量：老客户且产品多的客户更忠诚'
            },
            {
                'name': 'Age_Tenure',
                'features': ['Age', 'Tenure'],
                'type': 'multiply',
                'description': '年龄 × 任期：年轻新客户 vs 年老老客户，流失风险不同'
            },
            {
                'name': 'HasCrCard_IsActive',
                'features': ['HasCrCard', 'IsActiveMember'],
                'type': 'multiply',
                'description': '信用卡 × 活跃会员：有信用卡且活跃的客户更稳定'
            },
            {
                'name': 'Age_NumProducts',
                'features': ['Age', 'NumOfProducts'],
                'type': 'multiply',
                'description': '年龄 × 产品数量：不同年龄段对产品数量的敏感度不同'
            },
            {
                'name': 'Balance_EstimatedSalary',
                'features': ['Balance', 'EstimatedSalary'],
                'type': 'ratio',
                'description': '余额 / 薪资：相对富裕程度，可能影响流失决策'
            },
            {
                'name': 'CreditScore_Age',
                'features': ['CreditScore', 'Age'],
                'type': 'multiply',
                'description': '信用评分 × 年龄：不同年龄段的信用价值不同'
            },
            {
                'name': 'NumProducts_Balance',
                'features': ['NumOfProducts', 'Balance'],
                'type': 'multiply',
                'description': '产品数量 × 余额：产品多且余额高的客户是高价值客户'
            },
            {
                'name': 'IsActive_Age',
                'features': ['IsActiveMember', 'Age'],
                'type': 'multiply',
                'description': '活跃会员 × 年龄：不同年龄段的活跃程度影响不同'
            },
            {
                'name': 'Tenure_Balance',
                'features': ['Tenure', 'Balance'],
                'type': 'multiply',
                'description': '任期 × 余额：老客户高余额 vs 新客户高余额'
            }
        ]
    
    def _validate_features(self, X, feature_list):
        missing = [f for f in feature_list if f not in X.columns]
        if missing:
            return False, missing
        return True, []
    
    def _apply_interaction(self, X, spec):
        feat1, feat2 = spec['features'][0], spec['features'][1]
        
        if feat1 not in X.columns or feat2 not in X.columns:
            return None
        
        x1 = X[feat1].values.astype(float)
        x2 = X[feat2].values.astype(float)
        
        if spec['type'] == 'multiply':
            result = x1 * x2
        elif spec['type'] == 'add':
            result = x1 + x2
        elif spec['type'] == 'subtract':
            result = x1 - x2
        elif spec['type'] == 'ratio':
            result = np.where(x2 != 0, x1 / (x2 + 1e-8), 0)
        elif spec['type'] == 'divide':
            result = np.where(x1 != 0, x2 / (x1 + 1e-8), 0)
        else:
            result = x1 * x2
        
        return result
    
    def fit(self, X, custom_interactions=None):
        print("\n" + "=" * 60)
        print("特征工程：二阶交互特征拟合（仅在训练集上）")
        print("=" * 60)
        
        self._interaction_specs = []
        self._generated_features = []
        
        if custom_interactions:
            for spec in custom_interactions:
                valid, missing = self._validate_features(X, spec['features'])
                if valid:
                    self._interaction_specs.append(spec)
                    print(f"    [添加] 自定义交互特征: {spec['name']} ({spec['features']})")
                else:
                    print(f"    [跳过] 自定义交互特征 {spec['name']}，缺少特征: {missing}")
        
        print(f"\n    [预定义交互特征] 检查银行客户流失场景的特征组合...")
        
        available_specs = []
        for spec in self.churn_interaction_specs:
            valid, missing = self._validate_features(X, spec['features'])
            if valid:
                available_specs.append(spec)
                print(f"    ✓ 可用: {spec['name']}")
                print(f"        {spec['description']}")
            else:
                print(f"    ✗ 跳过: {spec['name']}，缺少特征: {missing}")
        
        self._interaction_specs = available_specs
        
        if len(self._interaction_specs) > 0:
            print(f"\n    [拟合] 准备生成 {len(self._interaction_specs)} 个交互特征...")
            
            sample_values = []
            for spec in self._interaction_specs:
                result = self._apply_interaction(X, spec)
                if result is not None:
                    sample_values.append(result)
                    self._generated_features.append(spec['name'])
            
            if sample_values:
                sample_matrix = np.column_stack(sample_values)
                self._scaler.fit(sample_matrix)
                print(f"    ✓ 交互特征标准化器已拟合")
        
        self._fitted = True
        print(f"\n    [完成] 共准备 {len(self._generated_features)} 个交互特征")
        
        return self
    
    def transform(self, X, scale=True):
        if not self._fitted:
            raise ValueError("FeatureEngineer尚未拟合，请先调用fit()")
        
        if len(self._interaction_specs) == 0:
            print("    [跳过] 没有可用的交互特征")
            return X.copy()
        
        print(f"\n    [变换] 生成 {len(self._generated_features)} 个交互特征...")
        
        X_transformed = X.copy()
        
        interaction_values = []
        for spec in self._interaction_specs:
            result = self._apply_interaction(X, spec)
            if result is not None:
                interaction_values.append(result)
                X_transformed[spec['name']] = result
                print(f"        ✓ 已生成: {spec['name']}")
        
        if scale and len(interaction_values) > 0:
            interaction_matrix = np.column_stack(interaction_values)
            scaled_matrix = self._scaler.transform(interaction_matrix)
            
            for i, spec in enumerate(self._interaction_specs):
                scaled_col_name = f"{spec['name']}_scaled"
                X_transformed[scaled_col_name] = scaled_matrix[:, i]
            print(f"        ✓ 已添加标准化版本的交互特征")
        
        print(f"\n    [完成] 交互特征生成完毕")
        print(f"        新增特征数: {len(self._generated_features) * (2 if scale else 1)}")
        print(f"        总特征数: {X_transformed.shape[1]}")
        
        return X_transformed
    
    def fit_transform(self, X, custom_interactions=None, scale=True):
        self.fit(X, custom_interactions)
        return self.transform(X, scale)
    
    def get_feature_info(self):
        if not self._fitted:
            return "尚未拟合"
        
        info = {
            'total_interactions': len(self._interaction_specs),
            'features': []
        }
        
        for spec in self._interaction_specs:
            info['features'].append({
                'name': spec['name'],
                'features': spec['features'],
                'type': spec['type'],
                'description': spec['description']
            })
        
        return info


class AdvancedFeatureEngineer(FeatureEngineer):
    def __init__(self, random_state=42):
        super().__init__(random_state)
        
        self.advanced_specs = {
            'age_groups': {
                'bins': [0, 30, 40, 50, 60, 100],
                'labels': ['Young', 'Middle_Young', 'Middle', 'Middle_Old', 'Old']
            },
            'balance_groups': {
                'bins': [-1, 50000, 100000, 150000, float('inf')],
                'labels': ['Low', 'Medium', 'High', 'Very_High']
            },
            'credit_groups': {
                'bins': [0, 400, 500, 600, 700, 850],
                'labels': ['Poor', 'Fair', 'Good', 'Very_Good', 'Excellent']
            }
        }
        
        self.group_encoders = {}
        self.group_bin_edges = {}
    
    def create_age_balance_segment(self, X):
        if 'Age' not in X.columns or 'Balance' not in X.columns:
            return X
        
        X_segment = X.copy()
        
        X_segment['Age_Group'] = pd.cut(
            X_segment['Age'],
            bins=self.advanced_specs['age_groups']['bins'],
            labels=self.advanced_specs['age_groups']['labels']
        )
        
        X_segment['Balance_Group'] = pd.cut(
            X_segment['Balance'],
            bins=self.advanced_specs['balance_groups']['bins'],
            labels=self.advanced_specs['balance_groups']['labels']
        )
        
        X_segment['Age_Balance_Segment'] = (
            X_segment['Age_Group'].astype(str) + '_' + 
            X_segment['Balance_Group'].astype(str)
        )
        
        return X_segment
    
    def create_risk_score(self, X):
        risk_factors = pd.Series(0, index=X.index)
        
        if 'Age' in X.columns:
            risk_factors += ((X['Age'] > 40) & (X['Age'] < 60)).astype(int) * 2
            risk_factors += (X['Age'] >= 60).astype(int) * 1
        
        if 'Balance' in X.columns:
            risk_factors += (X['Balance'] > 100000).astype(int) * 1.5
        
        if 'IsActiveMember' in X.columns:
            risk_factors += (X['IsActiveMember'] == 0).astype(int) * 2
        
        if 'NumOfProducts' in X.columns:
            risk_factors += (X['NumOfProducts'] == 1).astype(int) * 1
        
        if 'Tenure' in X.columns:
            risk_factors += (X['Tenure'] <= 2).astype(int) * 1
        
        return risk_factors
    
    def create_value_score(self, X):
        value_score = pd.Series(0, index=X.index)
        
        if 'Balance' in X.columns:
            value_score += X['Balance'] / 10000
        
        if 'NumOfProducts' in X.columns:
            value_score += X['NumOfProducts'] * 10
        
        if 'Tenure' in X.columns:
            value_score += X['Tenure'] * 2
        
        if 'CreditScore' in X.columns:
            value_score += (X['CreditScore'] - 400) / 100
        
        if 'IsActiveMember' in X.columns:
            value_score += X['IsActiveMember'] * 5
        
        return value_score
    
    def fit_advanced(self, X):
        print("\n" + "=" * 60)
        print("高级特征工程：分群和风险评分")
        print("=" * 60)
        
        for col, spec in self.advanced_specs.items():
            if col == 'age_groups' and 'Age' in X.columns:
                self.group_bin_edges['Age'] = spec['bins']
                print(f"    ✓ 年龄分群边界: {spec['bins']}")
            
            if col == 'balance_groups' and 'Balance' in X.columns:
                self.group_bin_edges['Balance'] = spec['bins']
                print(f"    ✓ 余额分群边界: {spec['bins']}")
            
            if col == 'credit_groups' and 'CreditScore' in X.columns:
                self.group_bin_edges['CreditScore'] = spec['bins']
                print(f"    ✓ 信用评分分群边界: {spec['bins']}")
        
        print(f"\n    [完成] 高级特征配置已准备")
        
        return self
    
    def transform_advanced(self, X, include_risk=True, include_value=True):
        X_advanced = X.copy()
        new_features = []
        
        print(f"\n    [高级特征变换]...")
        
        if include_risk:
            X_advanced['Risk_Score'] = self.create_risk_score(X)
            new_features.append('Risk_Score')
            print(f"        ✓ 已生成: Risk_Score (流失风险评分)")
        
        if include_value:
            X_advanced['Value_Score'] = self.create_value_score(X)
            new_features.append('Value_Score')
            print(f"        ✓ 已生成: Value_Score (客户价值评分)")
        
        if 'Risk_Score' in X_advanced.columns and 'Value_Score' in X_advanced.columns:
            X_advanced['Risk_Value_Ratio'] = X_advanced['Risk_Score'] / (X_advanced['Value_Score'] + 1)
            new_features.append('Risk_Value_Ratio')
            print(f"        ✓ 已生成: Risk_Value_Ratio (风险价值比)")
        
        print(f"\n    [完成] 共新增 {len(new_features)} 个高级特征")
        
        return X_advanced, new_features


def get_churn_feature_combinations():
    return [
        {
            'category': '人口统计特征交互',
            'interactions': [
                {'name': 'Age_Gender', 'features': ['Age', 'Gender'], 'type': 'multiply',
                 'desc': '不同性别的年龄分布对流失的影响'},
                {'name': 'Age_Geography', 'features': ['Age', 'Geography'], 'type': 'multiply',
                 'desc': '不同地区的年龄分布对流失的影响'},
            ]
        },
        {
            'category': '财务特征交互',
            'interactions': [
                {'name': 'Balance_Salary_Ratio', 'features': ['Balance', 'EstimatedSalary'], 'type': 'ratio',
                 'desc': '相对财富水平'},
                {'name': 'Credit_Balance', 'features': ['CreditScore', 'Balance'], 'type': 'multiply',
                 'desc': '信用状况与财务实力的组合'},
                {'name': 'NumProducts_Balance', 'features': ['NumOfProducts', 'Balance'], 'type': 'multiply',
                 'desc': '产品使用深度与财务实力'},
            ]
        },
        {
            'category': '行为特征交互',
            'interactions': [
                {'name': 'Active_Products', 'features': ['IsActiveMember', 'NumOfProducts'], 'type': 'multiply',
                 'desc': '活跃度与产品使用的组合'},
                {'name': 'CrCard_Active', 'features': ['HasCrCard', 'IsActiveMember'], 'type': 'multiply',
                 'desc': '信用卡持有与活跃度'},
                {'name': 'Tenure_Active', 'features': ['Tenure', 'IsActiveMember'], 'type': 'multiply',
                 'desc': '客户忠诚度与活跃度'},
            ]
        },
        {
            'category': '忠诚度特征交互',
            'interactions': [
                {'name': 'Tenure_Age', 'features': ['Tenure', 'Age'], 'type': 'multiply',
                 'desc': '客户任期与年龄的组合'},
                {'name': 'Tenure_NumProducts', 'features': ['Tenure', 'NumOfProducts'], 'type': 'multiply',
                 'desc': '任期与产品数量的忠诚度指标'},
                {'name': 'Age_Products', 'features': ['Age', 'NumOfProducts'], 'type': 'multiply',
                 'desc': '不同年龄段的产品使用习惯'},
            ]
        }
    ]
