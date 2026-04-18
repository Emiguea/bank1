import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_curve, accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score, cohen_kappa_score
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict
import warnings
warnings.filterwarnings('ignore')


class ModelEvaluator:
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.metrics_history = {}
    
    def calculate_basic_metrics(self, y_true, y_pred, y_prob=None):
        metrics = {}
        
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision'] = precision_score(y_true, y_pred, average='weighted')
        metrics['recall'] = recall_score(y_true, y_pred, average='weighted')
        metrics['f1_score'] = f1_score(y_true, y_pred, average='weighted')
        metrics['kappa'] = cohen_kappa_score(y_true, y_pred)
        
        if y_prob is not None:
            try:
                if len(y_prob.shape) == 1:
                    metrics['roc_auc'] = roc_auc_score(y_true, y_prob)
                else:
                    metrics['roc_auc'] = roc_auc_score(y_true, y_prob[:, 1])
            except:
                metrics['roc_auc'] = None
        
        return metrics
    
    def get_confusion_matrix(self, y_true, y_pred, labels=None):
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        return cm
    
    def get_classification_report(self, y_true, y_pred, target_names=None):
        report = classification_report(y_true, y_pred, target_names=target_names, output_dict=True)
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
    
    def k_fold_cross_validation(self, model, X, y, cv=5, scoring=None):
        if scoring is None:
            scoring = ['accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted', 'roc_auc']
        
        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=self.random_state)
        
        cv_results = {}
        
        for metric in scoring:
            try:
                scores = cross_val_score(
                    model, X, y, cv=skf, scoring=metric, n_jobs=-1
                )
                cv_results[metric] = {
                    'scores': scores,
                    'mean': np.mean(scores),
                    'std': np.std(scores),
                    'min': np.min(scores),
                    'max': np.max(scores)
                }
            except Exception as e:
                print(f"Warning: Could not compute {metric}: {e}")
                cv_results[metric] = None
        
        return cv_results
    
    def get_cv_predictions(self, model, X, y, cv=5, method='predict'):
        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=self.random_state)
        
        if method == 'predict':
            predictions = cross_val_predict(model, X, y, cv=skf, method='predict', n_jobs=-1)
        elif method == 'predict_proba':
            predictions = cross_val_predict(model, X, y, cv=skf, method='predict_proba', n_jobs=-1)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        return predictions
    
    def evaluate_model(self, model, X_test, y_test, model_name="Model"):
        y_pred = model.predict(X_test)
        
        try:
            y_prob = model.predict_proba(X_test)
        except:
            y_prob = None
        
        metrics = self.calculate_basic_metrics(y_test, y_pred, y_prob)
        metrics['model_name'] = model_name
        
        cm = self.get_confusion_matrix(y_test, y_pred)
        
        roc_data = None
        if y_prob is not None:
            roc_data = self.get_roc_curve(y_test, y_prob)
        
        pr_data = None
        if y_prob is not None:
            pr_data = self.get_precision_recall_curve(y_test, y_prob)
        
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
            print(f"No evaluation data found for model: {model_name}")
            return
        
        data = self.metrics_history[model_name]
        
        print("=" * 60)
        print(f"Evaluation Report: {model_name}")
        print("=" * 60)
        
        print("\n1. Performance Metrics:")
        print("-" * 40)
        metrics = data['metrics']
        for key, value in metrics.items():
            if key != 'model_name' and value is not None:
                print(f"  {key.upper()}: {value:.4f}")
        
        print("\n2. Confusion Matrix:")
        print("-" * 40)
        cm = data['confusion_matrix']
        print(f"  True Negatives: {cm[0,0]}")
        print(f"  False Positives: {cm[0,1]}")
        print(f"  False Negatives: {cm[1,0]}")
        print(f"  True Positives: {cm[1,1]}")
        
        if data['roc_data'] is not None:
            print(f"\n3. ROC AUC: {data['roc_data']['auc']:.4f}")
        
        if data['pr_data'] is not None:
            print(f"4. Precision-Recall AUC: {data['pr_data']['auc']:.4f}")
        
        print("\n" + "=" * 60)
