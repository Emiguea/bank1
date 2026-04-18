import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_preprocessing import DataPreprocessor
from models import ModelFactory, DecisionTreeModel, SVMModel, MLPModel
from evaluation import ModelEvaluator
from visualization import Visualizer


def generate_sample_data(n_samples=10000, random_state=42):
    np.random.seed(random_state)
    
    data = {
        'CreditScore': np.random.normal(650, 100, n_samples).astype(int),
        'Geography': np.random.choice(['France', 'Spain', 'Germany'], n_samples),
        'Gender': np.random.choice(['Male', 'Female'], n_samples),
        'Age': np.random.randint(18, 70, n_samples),
        'Tenure': np.random.randint(0, 11, n_samples),
        'Balance': np.random.normal(75000, 50000, n_samples),
        'NumOfProducts': np.random.randint(1, 5, n_samples),
        'HasCrCard': np.random.choice([0, 1], n_samples),
        'IsActiveMember': np.random.choice([0, 1], n_samples),
        'EstimatedSalary': np.random.normal(100000, 50000, n_samples)
    }
    
    df = pd.DataFrame(data)
    
    churn_prob = (
        0.05 +
        (df['Age'] > 40).astype(int) * 0.15 +
        (df['Balance'] > 100000).astype(int) * 0.1 +
        (df['IsActiveMember'] == 0).astype(int) * 0.1 +
        (df['NumOfProducts'] == 1).astype(int) * 0.05 +
        (df['Geography'] == 'Germany').astype(int) * 0.05
    )
    
    churn_prob = np.clip(churn_prob, 0, 0.6)
    df['Exited'] = (np.random.random(n_samples) < churn_prob).astype(int)
    
    return df


def load_and_preprocess_data(data_path):
    preprocessor = DataPreprocessor()
    df = preprocessor.load_data(data_path)
    
    print(f"\n    Original columns: {df.columns.tolist()}")
    print(f"    Original data shape: {df.shape}")
    
    drop_columns = ['RowNumber', 'CustomerId', 'Surname', 'EB']
    existing_drop = [col for col in drop_columns if col in df.columns]
    df = df.drop(columns=existing_drop, errors='ignore')
    
    print(f"    After dropping irrelevant columns: {df.shape}")
    print(f"    Target column 'Exited' distribution:")
    print(f"        Not Churn (0): {df['Exited'].value_counts().get(0, 0)} samples")
    print(f"        Churn (1): {df['Exited'].value_counts().get(1, 0)} samples")
    print(f"        Churn rate: {df['Exited'].mean()*100:.2f}%")
    
    return df


def run_churn_prediction_analysis(
    data_path=None,
    target_column='Exited',
    use_grid_search=False,
    cv_folds=5,
    sampling_strategy='combined'
):
    print("=" * 70)
    print("Bank Customer Churn Prediction Analysis System")
    print("=" * 70)
    
    if data_path is None:
        print("\n[1/6] Generating sample data...")
        df = generate_sample_data(n_samples=10000, random_state=42)
        print(f"    Sample data generated: {df.shape[0]} samples, {df.shape[1]} features")
    else:
        print(f"\n[1/6] Loading data from {data_path}...")
        df = load_and_preprocess_data(data_path)
        print(f"    Data loaded: {df.shape[0]} samples, {df.shape[1]} features")
    
    print("\n[2/6] Data preprocessing...")
    preprocessor = DataPreprocessor()
    
    categorical_columns = ['Geography', 'Gender']
    continuous_columns = ['CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'EstimatedSalary']
    binary_columns = ['HasCrCard', 'IsActiveMember']
    
    available_categorical = [col for col in categorical_columns if col in df.columns]
    available_continuous = [col for col in continuous_columns if col in df.columns]
    
    print(f"    Categorical columns: {available_categorical}")
    print(f"    Continuous columns: {available_continuous}")
    print(f"    Binary columns: {[col for col in binary_columns if col in df.columns]}")
    
    data = preprocessor.preprocess_pipeline(
        df,
        target_column=target_column,
        categorical_columns=available_categorical,
        continuous_columns=available_continuous,
        test_size=0.2,
        sampling_strategy=sampling_strategy,
        encoding_method='label'
    )
    
    X_train, X_test = data['X_train'], data['X_test']
    y_train, y_test = data['y_train'], data['y_test']
    feature_names = data['feature_names']
    
    print(f"    Training set: {X_train.shape[0]} samples")
    print(f"    Test set: {X_test.shape[0]} samples")
    print(f"    Number of features: {len(feature_names)}")
    
    print("\n[3/6] Initializing models...")
    dt_model = DecisionTreeModel(random_state=42)
    svm_model = SVMModel(random_state=42)
    mlp_model = MLPModel(random_state=42)
    
    models = {
        'Decision Tree': dt_model,
        'Support Vector Machine': svm_model,
        'Multi-Layer Perceptron': mlp_model
    }
    
    print(f"    Models initialized: {list(models.keys())}")
    
    print("\n[4/6] Training models...")
    evaluator = ModelEvaluator(random_state=42)
    cv_results = {}
    
    for name, model in models.items():
        print(f"\n    Training {name}...")
        
        if use_grid_search:
            print(f"    Performing GridSearchCV for {name}...")
            param_grid = model.get_default_param_grid()
            model.grid_search(X_train, y_train, param_grid, cv=cv_folds, scoring='roc_auc')
            print(f"    Best parameters: {model.best_params_}")
        else:
            model.fit(X_train, y_train)
        
        print(f"    Performing {cv_folds}-fold cross-validation...")
        cv_result = evaluator.k_fold_cross_validation(
            model.model, X_train, y_train, cv=cv_folds
        )
        cv_results[name] = cv_result
        
        acc_mean = cv_result.get('accuracy', {}).get('mean', 0)
        acc_std = cv_result.get('accuracy', {}).get('std', 0)
        print(f"    CV Accuracy: {acc_mean:.4f} (+/- {acc_std:.4f})")
        
        print(f"    Evaluating {name} on test set...")
        evaluator.evaluate_model(model, X_test, y_test, model_name=name)
    
    print("\n[5/6] Comparing model performance...")
    comparison_df = evaluator.compare_models()
    print("\n" + "=" * 70)
    print("Model Performance Comparison")
    print("=" * 70)
    print(comparison_df.to_string(index=False))
    print("=" * 70)
    
    print("\n[6/6] Generating visualizations...")
    visualizer = Visualizer(figsize=(12, 8), dpi=100)
    
    output_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'results')
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"    Saving results to: {output_dir}")
    
    fig1, axes1 = plt.subplots(1, 3, figsize=(18, 6))
    for idx, (name, data) in enumerate(evaluator.metrics_history.items()):
        if idx < 3:
            visualizer.plot_confusion_matrix(
                data['confusion_matrix'], 
                name, 
                ax=axes1[idx]
            )
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'confusion_matrices.png'), dpi=100, bbox_inches='tight')
    
    roc_data_dict = {}
    pr_data_dict = {}
    for name, data in evaluator.metrics_history.items():
        roc_data_dict[name] = data['roc_data']
        pr_data_dict[name] = data['pr_data']
    
    fig2, axes2 = plt.subplots(1, 2, figsize=(16, 7))
    visualizer.plot_roc_curve(roc_data_dict, ax=axes2[0])
    visualizer.plot_precision_recall_curve(pr_data_dict, ax=axes2[1])
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'roc_pr_curves.png'), dpi=100, bbox_inches='tight')
    
    fig3, ax3 = plt.subplots(figsize=(12, 7))
    visualizer.plot_metrics_comparison(comparison_df, ax=ax3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'metrics_comparison.png'), dpi=100, bbox_inches='tight')
    
    fig4, ax4 = plt.subplots(figsize=(12, 7))
    visualizer.plot_cv_results(cv_results, ax=ax4)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'cv_results.png'), dpi=100, bbox_inches='tight')
    
    if 'Decision Tree' in models:
        fig5, ax5 = plt.subplots(figsize=(12, 8))
        visualizer.plot_feature_importance(
            models['Decision Tree'].model,
            feature_names,
            'Decision Tree',
            top_n=15,
            ax=ax5
        )
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'feature_importance.png'), dpi=100, bbox_inches='tight')
    
    print("\n" + "=" * 70)
    print("Analysis Complete!")
    print("=" * 70)
    
    print("\nModel Applicability Analysis:")
    print("-" * 50)
    
    print("\n1. Decision Tree:")
    print("   - Strengths: Interpretability, handles non-linear relationships, feature importance")
    print("   - Weaknesses: Prone to overfitting, sensitive to small data changes")
    print("   - Best for: When model explainability is required, initial feature selection")
    
    print("\n2. Support Vector Machine (SVM):")
    print("   - Strengths: Effective in high-dimensional spaces, robust to overfitting")
    print("   - Weaknesses: Computationally expensive, less interpretable, sensitive to scaling")
    print("   - Best for: Complex decision boundaries, when computational resources allow")
    
    print("\n3. Multi-Layer Perceptron (Neural Network):")
    print("   - Strengths: Can learn complex patterns, handles large datasets well")
    print("   - Weaknesses: Black box, requires more data, sensitive to hyperparameters")
    print("   - Best for: Large datasets, when highest accuracy is priority over interpretability")
    
    print("\n" + "=" * 70)
    
    return {
        'models': models,
        'evaluator': evaluator,
        'comparison_df': comparison_df,
        'cv_results': cv_results,
        'feature_names': feature_names,
        'data': data
    }


if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(current_dir, 'Churn-Modelling-new.csv')
    
    print(f"Using data file: {data_path}")
    
    results = run_churn_prediction_analysis(
        data_path=data_path,
        target_column='Exited',
        use_grid_search=False,
        cv_folds=5,
        sampling_strategy='combined'
    )
