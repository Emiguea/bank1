import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold, KFold
from sklearn.metrics import make_scorer, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score


class BaseModel:
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.model = None
        self.best_params_ = None
        self.best_estimator_ = None
    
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
                print(f"        [GridSearchCV] 使用 StratifiedKFold（分层抽样）")
                print(f"        [GridSearchCV] 类别数: {validation['n_classes']}")
                print(f"        [GridSearchCV] 最小类别样本数: {validation['min_class_count']}")
                print(f"        [GridSearchCV] 类别分布: {validation['class_distribution']}")
                return StratifiedKFold(
                    n_splits=cv, 
                    shuffle=True, 
                    random_state=self.random_state
                )
            else:
                print(f"        [警告] 不适合分层抽样，使用普通 KFold")
                print(f"        [警告] 原因: 类别数={validation['n_classes']}, 最小类别样本数={validation['min_class_count']}")
        
        print(f"        [GridSearchCV] 使用普通 KFold")
        return KFold(
            n_splits=cv, 
            shuffle=True, 
            random_state=self.random_state
        )
    
    def fit(self, X, y):
        if self.model is None:
            raise NotImplementedError("Model not initialized")
        self.model.fit(X, y)
        return self
    
    def predict(self, X):
        if self.model is None:
            raise NotImplementedError("Model not initialized")
        return self.model.predict(X)
    
    def predict_proba(self, X):
        if self.model is None:
            raise NotImplementedError("Model not initialized")
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X)
        elif hasattr(self.model, 'decision_function'):
            decision = self.model.decision_function(X)
            if len(decision.shape) == 1:
                decision = decision.reshape(-1, 1)
                proba = np.hstack([1 - decision, decision])
                proba = np.clip(proba, 0, 1)
                return proba
            return decision
        raise NotImplementedError("Model does not support probability prediction")
    
    def grid_search(self, X, y, param_grid, cv=5, scoring='roc_auc', n_jobs=-1, stratify=True):
        if self.model is None:
            raise NotImplementedError("Model not initialized")
        
        print(f"\n    [GridSearchCV 配置]")
        print(f"        折数: {cv}")
        print(f"        评分指标: {scoring}")
        print(f"        随机种子: {self.random_state}")
        print(f"        请求分层: {stratify}")
        
        cv_splitter = self._get_cv_splitter(cv=cv, stratify=stratify, y=y)
        
        print(f"\n    [GridSearchCV] 开始搜索最优超参数...")
        print(f"    参数搜索空间: {param_grid}")
        
        grid = GridSearchCV(
            estimator=self.model,
            param_grid=param_grid,
            cv=cv_splitter,
            scoring=scoring,
            n_jobs=n_jobs,
            verbose=1,
            refit=True
        )
        
        grid.fit(X, y)
        
        self.best_params_ = grid.best_params_
        self.best_estimator_ = grid.best_estimator_
        self.model = grid.best_estimator_
        
        print(f"\n    [GridSearchCV 完成]")
        print(f"        最优参数: {self.best_params_}")
        print(f"        最优得分: {grid.best_score_:.4f}")
        
        return grid.cv_results_


class DecisionTreeModel(BaseModel):
    def __init__(self, random_state=42, **kwargs):
        super().__init__(random_state=random_state)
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
    def __init__(self, random_state=42, **kwargs):
        super().__init__(random_state=random_state)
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
    def __init__(self, random_state=42, **kwargs):
        super().__init__(random_state=random_state)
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
    def create_model(model_type, random_state=42, **kwargs):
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
            return models[model_type_lower](random_state=random_state, **kwargs)
        else:
            raise ValueError(f"Unknown model type: {model_type}. Available types: {list(models.keys())}")
    
    @staticmethod
    def create_all_models(random_state=42):
        return [
            DecisionTreeModel(random_state=random_state),
            SVMModel(random_state=random_state),
            MLPModel(random_state=random_state)
        ]
