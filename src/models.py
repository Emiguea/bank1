import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import make_scorer, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

try:
    from logger_config import get_logger, Logger
    LOGGER_AVAILABLE = True
except ImportError:
    LOGGER_AVAILABLE = False


class ConfidenceLevel:
    VERY_HIGH = "非常高"
    HIGH = "高"
    MEDIUM = "中等"
    LOW = "低"
    VERY_LOW = "非常低"
    
    @staticmethod
    def get_level(probability):
        if probability >= 0.9:
            return ConfidenceLevel.VERY_HIGH
        elif probability >= 0.75:
            return ConfidenceLevel.HIGH
        elif probability >= 0.6:
            return ConfidenceLevel.MEDIUM
        elif probability >= 0.4:
            return ConfidenceLevel.LOW
        else:
            return ConfidenceLevel.VERY_LOW
    
    @staticmethod
    def get_description(level):
        descriptions = {
            ConfidenceLevel.VERY_HIGH: "模型对该预测非常有信心，结果可靠性极高",
            ConfidenceLevel.HIGH: "模型对该预测有较高信心，结果可靠性高",
            ConfidenceLevel.MEDIUM: "模型对该预测有一定信心，结果有一定可靠性",
            ConfidenceLevel.LOW: "模型对该预测信心较低，结果可能不稳定",
            ConfidenceLevel.VERY_LOW: "模型对该预测非常不确定，结果仅供参考"
        }
        return descriptions.get(level, "未知")


class BaseModel:
    def __init__(self, random_state=42, logger=None):
        self.random_state = random_state
        self.model = None
        self.best_params_ = None
        self.best_estimator_ = None
        self.classes_ = None
        self._is_fitted = False
        
        if LOGGER_AVAILABLE:
            self._logger = logger if logger is not None else get_logger()
        else:
            self._logger = None
    
    def _log(self, level, msg, *args, **kwargs):
        if self._logger is not None:
            log_method = getattr(self._logger, level, None)
            if log_method is not None:
                log_method(msg, *args, **kwargs)
        elif level in ['info', 'warning', 'error']:
            indent = kwargs.get('indent', 4)
            indent_str = " " * indent
            if level == 'warning':
                print(f"{indent_str}⚠️  {msg}")
            elif level == 'error':
                print(f"{indent_str}✗ {msg}")
            else:
                print(f"{indent_str}{msg}")
    
    def _log_section(self, title):
        if self._logger is not None:
            self._logger.section(title)
        else:
            line = "=" * 70
            print(f"\n{line}")
            print(title)
            print(line)
    
    def fit(self, X, y):
        if self.model is None:
            raise NotImplementedError("Model not initialized")
        self.model.fit(X, y)
        if hasattr(self.model, 'classes_'):
            self.classes_ = self.model.classes_
        self._is_fitted = True
        return self
    
    def predict(self, X):
        if self.model is None:
            raise NotImplementedError("Model not initialized")
        return self.model.predict(X)
    
    def predict_proba(self, X):
        if self.model is None:
            raise NotImplementedError("Model not initialized")
        
        if hasattr(self.model, 'predict_proba'):
            try:
                proba = self.model.predict_proba(X)
                if len(proba.shape) == 1:
                    proba = np.column_stack([1 - proba, proba])
                return proba
            except Exception as e:
                self._log('warning', f"predict_proba 失败: {e}")
        
        if hasattr(self.model, 'decision_function'):
            try:
                decision = self.model.decision_function(X)
                if len(decision.shape) == 1:
                    prob_pos = 1 / (1 + np.exp(-decision))
                    proba = np.column_stack([1 - prob_pos, prob_pos])
                else:
                    prob_pos = 1 / (1 + np.exp(-decision))
                    proba = prob_pos / prob_pos.sum(axis=1, keepdims=True)
                return np.clip(proba, 0, 1)
            except Exception as e:
                self._log('warning', f"decision_function 失败: {e}")
        
        raise NotImplementedError("Model does not support probability prediction")
    
    def predict_with_confidence(self, X, threshold=0.5, return_dataframe=True):
        if not self._is_fitted and self.model is None:
            raise ValueError("Model has not been fitted yet. Call fit() first.")
        
        predictions = self.predict(X)
        probabilities = self.predict_proba(X)
        
        n_samples = X.shape[0]
        
        if len(probabilities.shape) == 1:
            probabilities = np.column_stack([1 - probabilities, probabilities])
        
        n_classes = probabilities.shape[1]
        
        if n_classes == 2:
            proba_class_0 = probabilities[:, 0]
            proba_class_1 = probabilities[:, 1]
            
            confidence = np.maximum(proba_class_0, proba_class_1)
            confidence_levels = [ConfidenceLevel.get_level(c) for c in confidence]
            confidence_descriptions = [ConfidenceLevel.get_description(l) for l in confidence_levels]
            
            will_churn = (predictions == 1) & (proba_class_1 >= threshold)
            churn_probability = np.where(will_churn, proba_class_1, 1 - proba_class_0)
            churn_probability = np.where(predictions == 1, proba_class_1, proba_class_0)
            
            result = {
                'prediction': predictions,
                'will_churn': will_churn,
                'churn_probability': churn_probability,
                'probability_class_0': proba_class_0,
                'probability_class_1': proba_class_1,
                'confidence': confidence,
                'confidence_level': confidence_levels,
                'confidence_description': confidence_descriptions,
                'threshold_used': threshold
            }
            
            if return_dataframe:
                df = pd.DataFrame({
                    '样本编号': range(n_samples),
                    '预测结果': ['流失' if p == 1 else '留存' for p in predictions],
                    '是否流失': ['是' if wc else '否' for wc in will_churn],
                    '流失概率(%)': [round(p * 100, 2) for p in proba_class_1],
                    '留存概率(%)': [round(p * 100, 2) for p in proba_class_0],
                    '置信度': [round(c * 100, 2) for c in confidence],
                    '置信等级': confidence_levels,
                    '置信说明': confidence_descriptions
                })
                return df, result
            else:
                return result
        else:
            confidence = np.max(probabilities, axis=1)
            confidence_levels = [ConfidenceLevel.get_level(c) for c in confidence]
            confidence_descriptions = [ConfidenceLevel.get_description(l) for l in confidence_levels]
            
            result = {
                'prediction': predictions,
                'probabilities': probabilities,
                'confidence': confidence,
                'confidence_level': confidence_levels,
                'confidence_description': confidence_descriptions
            }
            
            if return_dataframe:
                data = {
                    '样本编号': range(n_samples),
                    '预测结果': predictions,
                    '置信度': [round(c * 100, 2) for c in confidence],
                    '置信等级': confidence_levels,
                    '置信说明': confidence_descriptions
                }
                for i in range(n_classes):
                    data[f'类别{i}概率(%)'] = [round(p * 100, 2) for p in probabilities[:, i]]
                
                df = pd.DataFrame(data)
                return df, result
            else:
                return result
    
    def get_confidence_summary(self, X, threshold=0.5):
        df, result = self.predict_with_confidence(X, threshold, return_dataframe=True)
        
        summary = {
            'total_samples': len(df),
            'threshold_used': threshold,
            
            'predicted_churn': len(df[df['预测结果'] == '流失']),
            'predicted_stay': len(df[df['预测结果'] == '留存']),
            
            'churn_rate_predict': len(df[df['预测结果'] == '流失']) / len(df),
            
            'confidence_stats': df['置信度'].describe(),
            
            'confidence_distribution': df['置信等级'].value_counts().to_dict(),
            
            'high_confidence_churn': len(df[(df['预测结果'] == '流失') & 
                                            (df['置信等级'].isin(['高', '非常高']))]),
            'high_confidence_stay': len(df[(df['预测结果'] == '留存') & 
                                           (df['置信等级'].isin(['高', '非常高']))]),
            
            'low_confidence_churn': len(df[(df['预测结果'] == '流失') & 
                                           (df['置信等级'].isin(['低', '非常低']))]),
            'low_confidence_stay': len(df[(df['预测结果'] == '留存') & 
                                          (df['置信等级'].isin(['低', '非常低']))]),
            
            'examples_high_confidence_churn': df[
                (df['预测结果'] == '流失') & 
                (df['置信等级'].isin(['高', '非常高']))
            ].head(10).to_dict('records'),
            
            'examples_high_confidence_stay': df[
                (df['预测结果'] == '留存') & 
                (df['置信等级'].isin(['高', '非常高']))
            ].head(10).to_dict('records'),
            
            'examples_low_confidence': df[
                df['置信等级'].isin(['低', '非常低'])
            ].head(10).to_dict('records')
        }
        
        return summary, df
    
    def print_confidence_summary(self, X, threshold=0.5, max_examples=5):
        summary, df = self.get_confidence_summary(X, threshold)
        
        self._log_section("预测置信度分析报告")
        
        self._log('info', "📊 总体情况:")
        self._log('info', f"总样本数: {summary['total_samples']}")
        self._log('info', f"使用阈值: {summary['threshold_used']} (概率超过此值视为流失)")
        
        self._log('info', "\n📈 预测分布:")
        self._log('info', f"预测流失: {summary['predicted_churn']} 人 ({summary['churn_rate_predict']*100:.2f}%)")
        self._log('info', f"预测留存: {summary['predicted_stay']} 人 ({(1-summary['churn_rate_predict'])*100:.2f}%)")
        
        self._log('info', "\n📉 置信度统计:")
        stats = summary['confidence_stats']
        self._log('info', f"平均置信度: {stats['mean']:.2f}%")
        self._log('info', f"置信度标准差: {stats['std']:.2f}%")
        self._log('info', f"最低置信度: {stats['min']:.2f}%")
        self._log('info', f"最高置信度: {stats['max']:.2f}%")
        
        self._log('info', "\n🎯 置信等级分布:")
        for level, count in sorted(summary['confidence_distribution'].items()):
            percentage = count / summary['total_samples'] * 100
            self._log('info', f"{level}: {count} 人 ({percentage:.2f}%)")
        
        self._log('info', "\n⭐ 高置信度预测:")
        self._log('info', f"高置信度流失: {summary['high_confidence_churn']} 人")
        self._log('info', f"高置信度留存: {summary['high_confidence_stay']} 人")
        
        self._log('info', "\n⚠️  低置信度预测 (需要特别关注):")
        self._log('info', f"低置信度流失: {summary['low_confidence_churn']} 人")
        self._log('info', f"低置信度留存: {summary['low_confidence_stay']} 人")
        
        if summary['examples_high_confidence_churn'] and max_examples > 0:
            self._log('info', f"\n📋 高置信度流失客户示例 (前{min(max_examples, len(summary['examples_high_confidence_churn']))}人):")
            for i, example in enumerate(summary['examples_high_confidence_churn'][:max_examples]):
                self._log('info', f"\n客户 {i+1}:")
                self._log('info', f"样本编号: {example['样本编号']}")
                self._log('info', f"预测结果: {example['预测结果']}")
                self._log('info', f"流失概率: {example['流失概率(%)']}%")
                self._log('info', f"留存概率: {example['留存概率(%)']}%")
                self._log('info', f"置信度: {example['置信度']}%")
                self._log('info', f"置信等级: {example['置信等级']}")
                self._log('info', f"说明: {example['置信说明']}")
        
        if summary['examples_low_confidence'] and max_examples > 0:
            self._log('info', f"\n⚠️  低置信度预测示例 (前{min(max_examples, len(summary['examples_low_confidence']))}人):")
            self._log('info', "建议：这些客户的预测结果不确定性较高，可能需要进一步分析或人工审核")
            for i, example in enumerate(summary['examples_low_confidence'][:max_examples]):
                self._log('info', f"\n客户 {i+1}:")
                self._log('info', f"样本编号: {example['样本编号']}")
                self._log('info', f"预测结果: {example['预测结果']}")
                self._log('info', f"流失概率: {example['流失概率(%)']}%")
                self._log('info', f"留存概率: {example['留存概率(%)']}%")
                self._log('info', f"置信度: {example['置信度']}%")
                self._log('info', f"置信等级: {example['置信等级']}")
                self._log('info', f"说明: {example['置信说明']}")
        
        self._log_section("业务建议:")
        self._log('info', f"""
1. 高置信度流失客户:
   - 流失概率高且模型有信心 → 优先进行客户挽留
   - 建议：主动联系、提供优惠、改善服务

2. 高置信度留存客户:
   - 留存概率高且模型有信心 → 维护当前关系即可
   - 建议：定期回访、保持满意度

3. 低置信度预测:
   - 模型不确定 → 需要特别关注
   - 建议：
     * 收集更多特征数据
     * 人工审核这些客户的情况
     * 考虑使用其他模型或方法
     * 这些客户可能处于"摇摆"状态，需要重点关注

4. 阈值调整:
   - 当前阈值: {threshold}
   - 如果希望更严格地识别流失客户，可以降低阈值
   - 如果希望只识别最可能流失的客户，可以提高阈值
""")
        
        return summary, df
    
    def grid_search(self, X, y, param_grid, cv=5, scoring='roc_auc', n_jobs=-1, stratify=True):
        if self.model is None:
            raise NotImplementedError("Model not initialized")
        
        if stratify:
            try:
                from sklearn.model_selection import StratifiedKFold
                n_classes = len(np.unique(y))
                class_counts = np.bincount(y.astype(int))
                min_class_count = class_counts.min()
                
                if n_classes >= 2 and min_class_count >= 2:
                    cv = StratifiedKFold(n_splits=cv, shuffle=True, random_state=self.random_state)
                    self._log('info', "[GridSearchCV] 使用 StratifiedKFold（分层抽样）")
                else:
                    from sklearn.model_selection import KFold
                    self._log('info', "[GridSearchCV] 不适合分层抽样，使用 KFold")
                    self._log('info', f"原因: 类别数={n_classes}, 最小类别样本数={min_class_count}")
                    cv = KFold(n_splits=cv, shuffle=True, random_state=self.random_state)
            except Exception as e:
                from sklearn.model_selection import KFold
                self._log('warning', f"[GridSearchCV] 分层抽样失败，使用 KFold: {e}")
                cv = KFold(n_splits=cv, shuffle=True, random_state=self.random_state)
        else:
            from sklearn.model_selection import KFold
            cv = KFold(n_splits=cv, shuffle=True, random_state=self.random_state)
            self._log('info', "[GridSearchCV] 使用 KFold（非分层抽样）")
        
        grid = GridSearchCV(
            estimator=self.model,
            param_grid=param_grid,
            cv=cv,
            scoring=scoring,
            n_jobs=n_jobs,
            verbose=1,
            refit=True
        )
        
        grid.fit(X, y)
        self.best_params_ = grid.best_params_
        self.best_estimator_ = grid.best_estimator_
        self.model = grid.best_estimator_
        self._is_fitted = True
        
        return grid.cv_results_


class DecisionTreeModel(BaseModel):
    def __init__(self, random_state=42, logger=None, **kwargs):
        super().__init__(random_state=random_state, logger=logger)
        self.model = DecisionTreeClassifier(random_state=random_state, **kwargs)
        self.name = "Decision Tree"
    
    def get_default_param_grid(self):
        return {
            'criterion': ['gini', 'entropy'],
            'max_depth': [None, 5, 10, 15, 20],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2', None]
        }


class SVMModel(BaseModel):
    def __init__(self, random_state=42, logger=None, **kwargs):
        super().__init__(random_state=random_state, logger=logger)
        self.model = SVC(random_state=random_state, probability=True, **kwargs)
        self.name = "Support Vector Machine"
    
    def get_default_param_grid(self):
        return {
            'C': [0.1, 1, 10, 100],
            'kernel': ['linear', 'rbf', 'poly', 'sigmoid'],
            'gamma': ['scale', 'auto', 0.1, 0.01],
            'degree': [2, 3, 4]
        }


class MLPModel(BaseModel):
    def __init__(self, random_state=42, logger=None, **kwargs):
        super().__init__(random_state=random_state, logger=logger)
        self.model = MLPClassifier(random_state=random_state, early_stopping=True, **kwargs)
        self.name = "Multi-Layer Perceptron"
    
    def get_default_param_grid(self):
        return {
            'hidden_layer_sizes': [(64,), (128,), (64, 32), (128, 64)],
            'activation': ['relu', 'tanh', 'logistic'],
            'solver': ['adam', 'sgd'],
            'alpha': [0.0001, 0.001, 0.01],
            'learning_rate': ['constant', 'adaptive']
        }


class ModelFactory:
    @staticmethod
    def create_model(model_type, random_state=42, logger=None, **kwargs):
        models = {
            'decision_tree': DecisionTreeModel,
            'dt': DecisionTreeModel,
            'svm': SVMModel,
            'svc': SVMModel,
            'mlp': MLPModel,
            'neural_network': MLPModel
        }
        
        model_type_lower = model_type.lower()
        if model_type_lower in models:
            return models[model_type_lower](random_state=random_state, logger=logger, **kwargs)
        else:
            raise ValueError(f"Unknown model type: {model_type}. Available types: {list(models.keys())}")
    
    @staticmethod
    def create_all_models(random_state=42, logger=None):
        return [
            DecisionTreeModel(random_state=random_state, logger=logger),
            SVMModel(random_state=random_state, logger=logger),
            MLPModel(random_state=random_state, logger=logger)
        ]
