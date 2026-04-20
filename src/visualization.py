import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


class Visualizer:
    def __init__(self, figsize=(12, 8), dpi=100):
        self.figsize = figsize
        self.dpi = dpi
        self.colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        self.marker_styles = ['o', 's', '^', 'D', 'v']
    
    def plot_confusion_matrix(self, cm, model_name, labels=None, ax=None):
        if labels is None:
            labels = ['No Churn', 'Churn']
        
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        
        cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=labels,
            yticklabels=labels,
            ax=ax,
            cbar_kws={'label': 'Count'}
        )
        
        ax.set_title(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold')
        ax.set_xlabel('Predicted Label', fontsize=12)
        ax.set_ylabel('True Label', fontsize=12)
        
        return ax
    
    def plot_roc_curve(self, roc_data_dict, model_names=None, ax=None):
        if model_names is None:
            model_names = list(roc_data_dict.keys())
        
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        
        ax.plot([0, 1], [0, 1], 'k--', label='Random Guess (AUC = 0.5)')
        
        for i, name in enumerate(model_names):
            if name in roc_data_dict and roc_data_dict[name] is not None:
                data = roc_data_dict[name]
                ax.plot(
                    data['fpr'],
                    data['tpr'],
                    color=self.colors[i % len(self.colors)],
                    marker=self.marker_styles[i % len(self.marker_styles)],
                    markevery=0.1,
                    label=f'{name} (AUC = {data["auc"]:.4f})'
                )
        
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title('ROC Curve Comparison', fontsize=14, fontweight='bold')
        ax.legend(loc='lower right', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        return ax
    
    def plot_precision_recall_curve(self, pr_data_dict, model_names=None, ax=None):
        if model_names is None:
            model_names = list(pr_data_dict.keys())
        
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        
        for i, name in enumerate(model_names):
            if name in pr_data_dict and pr_data_dict[name] is not None:
                data = pr_data_dict[name]
                ax.plot(
                    data['recall'],
                    data['precision'],
                    color=self.colors[i % len(self.colors)],
                    marker=self.marker_styles[i % len(self.marker_styles)],
                    markevery=0.1,
                    label=f'{name} (PR AUC = {data["auc"]:.4f})'
                )
        
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('Recall', fontsize=12)
        ax.set_ylabel('Precision', fontsize=12)
        ax.set_title('Precision-Recall Curve Comparison', fontsize=14, fontweight='bold')
        ax.legend(loc='lower left', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        return ax
    
    def plot_metrics_comparison(self, comparison_df, metrics=None, ax=None):
        if metrics is None:
            metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
        
        available_metrics = [m for m in metrics if m in comparison_df.columns]
        
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        
        x = np.arange(len(available_metrics))
        width = 0.25
        
        model_names = comparison_df['model_name'].tolist()
        
        for i, (_, row) in enumerate(comparison_df.iterrows()):
            values = [row[m] if pd.notna(row[m]) else 0 for m in available_metrics]
            ax.bar(
                x + i * width - width,
                values,
                width,
                label=row['model_name'],
                color=self.colors[i % len(self.colors)],
                alpha=0.8
            )
        
        ax.set_xlabel('Metrics', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Model Performance Metrics Comparison', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([m.upper().replace('_', ' ') for m in available_metrics], rotation=45, ha='right')
        ax.legend(loc='lower right', fontsize=10)
        ax.set_ylim([0, 1.1])
        ax.grid(True, alpha=0.3, axis='y')
        
        for rect in ax.patches:
            height = rect.get_height()
            if height > 0:
                ax.annotate(
                    f'{height:.3f}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center',
                    va='bottom',
                    fontsize=8
                )
        
        return ax
    
    def plot_cv_results(self, cv_results_dict, model_names=None, ax=None):
        if model_names is None:
            model_names = list(cv_results_dict.keys())
        
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        
        boxplot_data = []
        labels = []
        
        for name in model_names:
            if name in cv_results_dict and 'accuracy' in cv_results_dict[name]:
                acc_data = cv_results_dict[name]['accuracy']
                if acc_data is not None and 'scores' in acc_data:
                    boxplot_data.append(acc_data['scores'])
                    labels.append(f"{name}\n(mean={acc_data['mean']:.3f})")
        
        if boxplot_data:
            bp = ax.boxplot(
                boxplot_data,
                patch_artist=True,
                labels=labels,
                medianprops={'color': 'red', 'linewidth': 2},
                boxprops={'linewidth': 1.5},
                whiskerprops={'linewidth': 1.5},
                capprops={'linewidth': 1.5}
            )
            
            for patch, color in zip(bp['boxes'], self.colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            
            ax.set_ylabel('Accuracy Score', fontsize=12)
            ax.set_title('K-Fold Cross Validation Results', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='y')
            ax.set_ylim([0, 1.1])
        
        return ax
    
    def plot_feature_importance(self, model, feature_names, model_name, top_n=20, ax=None):
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importances = np.abs(model.coef_[0]) if len(model.coef_.shape) > 1 else np.abs(model.coef_)
        else:
            print(f"Model {model_name} does not support feature importance extraction")
            return ax
        
        indices = np.argsort(importances)[::-1]
        
        if top_n and len(indices) > top_n:
            indices = indices[:top_n]
        
        sorted_importances = importances[indices]
        sorted_features = [feature_names[i] for i in indices]
        
        y_pos = np.arange(len(sorted_features))
        
        ax.barh(y_pos, sorted_importances, color=self.colors[0], alpha=0.7)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(sorted_features)
        ax.invert_yaxis()
        
        ax.set_xlabel('Importance', fontsize=12)
        ax.set_ylabel('Features', fontsize=12)
        ax.set_title(f'Feature Importance - {model_name}', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
        
        return ax
    
    def create_complete_report(self, evaluator, comparison_df, cv_results=None, 
                                feature_importance_data=None, save_path=None):
        fig = plt.figure(figsize=(20, 24))
        
        gs = fig.add_gridspec(4, 2, hspace=0.4, wspace=0.3)
        
        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1])
        ax3 = fig.add_subplot(gs[1, 0])
        ax4 = fig.add_subplot(gs[1, 1])
        ax5 = fig.add_subplot(gs[2, :])
        ax6 = fig.add_subplot(gs[3, :])
        
        roc_data_dict = {}
        pr_data_dict = {}
        for name, data in evaluator.metrics_history.items():
            roc_data_dict[name] = data['roc_data']
            pr_data_dict[name] = data['pr_data']
        
        self.plot_roc_curve(roc_data_dict, ax=ax1)
        
        self.plot_precision_recall_curve(pr_data_dict, ax=ax2)
        
        self.plot_metrics_comparison(comparison_df, ax=ax3)
        
        if 'Decision Tree' in evaluator.metrics_history:
            cm = evaluator.metrics_history['Decision Tree']['confusion_matrix']
            self.plot_confusion_matrix(cm, 'Decision Tree', ax=ax4)
        
        if cv_results:
            self.plot_cv_results(cv_results, ax=ax5)
        
        if feature_importance_data:
            model, feature_names, model_name = feature_importance_data
            self.plot_feature_importance(model, feature_names, model_name, ax=ax6)
        
        plt.suptitle(
            'Bank Customer Churn Prediction - Comprehensive Model Analysis Report',
            fontsize=18,
            fontweight='bold',
            y=0.99
        )
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            print(f"Report saved to: {save_path}")
        
        return fig
    
    def show_all_plots(self):
        plt.show()
