import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_curve, accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score, cohen_kappa_score
)
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_score, cross_val_predict
import warnings
warnings.filterwarnings('ignore')


class ModelEvaluator:
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.metrics_history = {}
    
    def _validate_stratify_eligibility(self, y):
        try:
            y_series = pd.Series(y)
            class_counts = y_series.value_counts()
            n_classes = len(class_counts)
            min_class_count = class_counts.min()
            
            return {
                'eligible': n_classes >= 2 and min_class_count >= 2,
                'n_classes': n_classes,
                'min_class_count': min_class_count,
                'class_distribution': class_counts.to_dict()
            }
        except Exception as e:
            return {
                'eligible': False,
                'error': str(e),
                'n_classes': 0,
                'min_class_count': 0,
                'class_distribution': {}
            }
    
    def _get_cv_splitter(self, cv=5, stratify=True, y=None):
        if stratify and y is not None:
            validation = self._validate_stratify_eligibility(y)
            
            if validation['eligible']:
                print(f"        [交叉验证] 使用 StratifiedKFold（分层抽样）")
                print(f"        [交叉验证] 类别数: {validation['n_classes']}")
                print(f"        [交叉验证] 最小类别样本数: {validation['min_class_count']}")
                print(f"        [交叉验证] 类别分布: {validation['class_distribution']}")
                return StratifiedKFold(
                    n_splits=cv, 
                    shuffle=True, 
                    random_state=self.random_state
                )
            else:
                print(f"        [警告] 不适合分层抽样，使用普通 KFold")
                print(f"        [警告] 原因: 类别数={validation['n_classes']}, 最小类别样本数={validation['min_class_count']}")
                if 'error' in validation:
                    print(f"        [警告] 详细信息: {validation['error']}")
        
        print(f"        [交叉验证] 使用普通 KFold")
        return KFold(
            n_splits=cv, 
            shuffle=True, 
            random_state=self.random_state
        )
    
    def calculate_basic_metrics(self, y_true, y_pred, y_prob=None):
        metrics = {}
        
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision'] = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        metrics['recall'] = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        metrics['f1_score'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        metrics['kappa'] = cohen_kappa_score(y_true, y_pred)
        
        if y_prob is not None:
            try:
                if len(y_prob.shape) == 1:
                    metrics['roc_auc'] = roc_auc_score(y_true, y_prob)
                else:
                    metrics['roc_auc'] = roc_auc_score(y_true, y_prob[:, 1])
            except Exception as e:
                print(f"        [警告] 计算 ROC AUC 失败: {e}")
                metrics['roc_auc'] = None
        
        return metrics
    
    def get_confusion_matrix(self, y_true, y_pred, labels=None):
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        return cm
    
    def get_classification_report(self, y_true, y_pred, target_names=None):
        report = classification_report(y_true, y_pred, target_names=target_names, output_dict=True, zero_division=0)
        return report
    
    def get_roc_curve(self, y_true, y_prob):
        if len(y_prob.shape) == 1:
            fpr, tpr, thresholds = roc_curve(y_true, y_prob)
        else:
            fpr, tpr, thresholds = roc_curve(y_true, y_prob[:, 1])
        
        roc_auc = auc(fpr, tpr)
        return {
            'fpr': fpr,
            'tpr': tpr,
            'thresholds': thresholds,
            'auc': roc_auc
        }
    
    def get_precision_recall_curve(self, y_true, y_prob):
        if len(y_prob.shape) == 1:
            precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
        else:
            precision, recall, thresholds = precision_recall_curve(y_true, y_prob[:, 1])
        
        pr_auc = auc(recall, precision)
        return {
            'precision': precision,
            'recall': recall,
            'thresholds': thresholds,
            'auc': pr_auc
        }
    
    def k_fold_cross_validation(self, model, X, y, cv=5, scoring=None, stratify=True):
        if scoring is None:
            scoring = ['accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted', 'roc_auc']
        
        print(f"\n    [交叉验证配置]")
        print(f"        折数: {cv}")
        print(f"        随机种子: {self.random_state}")
        print(f"        请求分层: {stratify}")
        
        cv_splitter = self._get_cv_splitter(cv=cv, stratify=stratify, y=y)
        
        cv_results = {}
        
        for metric in scoring:
            try:
                print(f"\n        计算指标: {metric}")
                
                scores = cross_val_score(
                    model, X, y, 
                    cv=cv_splitter, 
                    scoring=metric, 
                    n_jobs=-1
                )
                
                cv_results[metric] = {
                    'scores': scores.tolist(),
                    'mean': float(np.mean(scores)),
                    'std': float(np.std(scores)),
                    'min': float(np.min(scores)),
                    'max': float(np.max(scores)),
                    'median': float(np.median(scores)),
                    'cv_folds': cv,
                    'stratified': stratify and self._validate_stratify_eligibility(y)['eligible']
                }
                
                print(f"            分数: {[round(s, 4) for s in scores]}")
                print(f"            均值: {cv_results[metric]['mean']:.4f}")
                print(f"            标准差: {cv_results[metric]['std']:.4f}")
                print(f"            范围: [{cv_results[metric]['min']:.4f}, {cv_results[metric]['max']:.4f}]")
                
            except Exception as e:
                print(f"        [警告] 计算 {metric} 失败: {e}")
                cv_results[metric] = None
        
        return cv_results
    
    def get_cv_predictions(self, model, X, y, cv=5, method='predict', stratify=True):
        print(f"\n    [交叉验证预测]")
        print(f"        折数: {cv}")
        print(f"        方法: {method}")
        print(f"        分层: {stratify}")
        
        cv_splitter = self._get_cv_splitter(cv=cv, stratify=stratify, y=y)
        
        if method == 'predict':
            predictions = cross_val_predict(model, X, y, cv=cv_splitter, method='predict', n_jobs=-1)
        elif method == 'predict_proba':
            predictions = cross_val_predict(model, X, y, cv=cv_splitter, method='predict_proba', n_jobs=-1)
        else:
            raise ValueError(f"未知方法: {method}")
        
        return predictions
    
    def evaluate_model(self, model, X_test, y_test, model_name="Model"):
        print(f"\n    [模型评估] {model_name}")
        
        y_pred = model.predict(X_test)
        
        try:
            y_prob = model.predict_proba(X_test)
        except Exception as e:
            print(f"        [警告] 无法获取预测概率: {e}")
            y_prob = None
        
        metrics = self.calculate_basic_metrics(y_test, y_pred, y_prob)
        metrics['model_name'] = model_name
        
        cm = self.get_confusion_matrix(y_test, y_pred)
        
        print(f"\n        性能指标:")
        for key, value in metrics.items():
            if key != 'model_name' and value is not None:
                print(f"            {key.upper()}: {value:.4f}")
        
        print(f"\n        混淆矩阵:")
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            print(f"            True Negatives (TN): {tn}")
            print(f"            False Positives (FP): {fp}")
            print(f"            False Negatives (FN): {fn}")
            print(f"            True Positives (TP): {tp}")
        else:
            print(f"            {cm}")
        
        roc_data = None
        if y_prob is not None:
            try:
                roc_data = self.get_roc_curve(y_test, y_prob)
                print(f"            ROC AUC: {roc_data['auc']:.4f}")
            except Exception as e:
                print(f"        [警告] 计算 ROC 曲线失败: {e}")
        
        pr_data = None
        if y_prob is not None:
            try:
                pr_data = self.get_precision_recall_curve(y_test, y_prob)
                print(f"            PR AUC: {pr_data['auc']:.4f}")
            except Exception as e:
                print(f"        [警告] 计算 PR 曲线失败: {e}")
        
        self.metrics_history[model_name] = {
            'metrics': metrics,
            'confusion_matrix': cm,
            'roc_data': roc_data,
            'pr_data': pr_data,
            'y_true': y_test,
            'y_pred': y_pred,
            'y_prob': y_prob
        }
        
        return {
            'metrics': metrics,
            'confusion_matrix': cm,
            'roc_data': roc_data,
            'pr_data': pr_data
        }
    
    def compare_models(self, model_names=None):
        if model_names is None:
            model_names = list(self.metrics_history.keys())
        
        comparison_data = []
        
        for name in model_names:
            if name in self.metrics_history:
                metrics = self.metrics_history[name]['metrics'].copy()
                metrics['model_name'] = name
                comparison_data.append(metrics)
        
        comparison_df = pd.DataFrame(comparison_data)
        return comparison_df
    
    def print_evaluation_report(self, model_name):
        if model_name not in self.metrics_history:
            print(f"未找到模型 {model_name} 的评估数据")
            return
        
        data = self.metrics_history[model_name]
        
        print("\n" + "=" * 60)
        print(f"评估报告: {model_name}")
        print("=" * 60)
        
        print("\n1. 性能指标:")
        print("-" * 40)
        metrics = data['metrics']
        for key, value in metrics.items():
            if key != 'model_name' and value is not None:
                print(f"  {key.upper()}: {value:.4f}")
        
        print("\n2. 混淆矩阵:")
        print("-" * 40)
        cm = data['confusion_matrix']
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            print(f"  True Negatives:  {tn}")
            print(f"  False Positives: {fp}")
            print(f"  False Negatives: {fn}")
            print(f"  True Positives:  {tp}")
        else:
            print(f"  {cm}")
        
        if data['roc_data'] is not None:
            print(f"\n3. ROC AUC: {data['roc_data']['auc']:.4f}")
        
        if data['pr_data'] is not None:
            print(f"4. Precision-Recall AUC: {data['pr_data']['auc']:.4f}")
        
        print("\n" + "=" * 60)
