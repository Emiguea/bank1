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

RANDOM_STATE = 42


def set_global_random_seed(seed=42):
    np.random.seed(seed)
    import random
    random.seed(seed)
    
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
    
    print(f"[全局配置] 随机种子已固定为: {seed}")
    return seed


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


def load_data(data_path):
    preprocessor = DataPreprocessor(random_state=RANDOM_STATE)
    df = preprocessor.load_data(data_path)
    
    print(f"\n    [数据加载] 原始列名: {df.columns.tolist()}")
    print(f"    [数据加载] 原始形状: {df.shape}")
    
    drop_columns = ['RowNumber', 'CustomerId', 'Surname', 'EB']
    existing_drop = [col for col in drop_columns if col in df.columns]
    
    if existing_drop:
        df = df.drop(columns=existing_drop, errors='ignore')
        print(f"    [数据清洗] 已删除无关列: {existing_drop}")
    
    print(f"    [数据清洗] 处理后形状: {df.shape}")
    
    if 'Exited' in df.columns:
        churn_dist = df['Exited'].value_counts()
        churn_rate = df['Exited'].mean() * 100
        print(f"\n    [目标分布] Exited列分布:")
        print(f"        未流失 (0): {churn_dist.get(0, 0)} 样本")
        print(f"        流失 (1): {churn_dist.get(1, 0)} 样本")
        print(f"        流失率: {churn_rate:.2f}%")
        
        if churn_rate < 10 or churn_rate > 40:
            print(f"        [警告] 类别分布严重不平衡，建议使用采样策略")
    
    return df


def run_churn_prediction_analysis(
    data_path=None,
    target_column='Exited',
    use_grid_search=False,
    cv_folds=5,
    sampling_strategy='combined',
    encoding_method='label',
    apply_binning=True,
    binning_strategy='quantile',
    n_bins=5,
    test_size=0.2,
    random_state=RANDOM_STATE,
    apply_interactions=True,
    apply_advanced_features=True,
    custom_interactions=None
):
    print("\n" + "=" * 70)
    print("银行客户流失预测分析系统")
    print(f"全局随机种子: {random_state}")
    print("=" * 70)
    
    set_global_random_seed(random_state)
    
    if data_path is None:
        print("\n[1/6] 生成样本数据...")
        df = generate_sample_data(n_samples=10000, random_state=random_state)
        print(f"    已生成样本数据: {df.shape[0]} 样本, {df.shape[1]} 特征")
    else:
        print(f"\n[1/6] 从文件加载数据: {data_path}")
        df = load_data(data_path)
        print(f"    数据加载完成: {df.shape[0]} 样本, {df.shape[1]} 特征")
    
    print("\n[2/6] 数据预处理（无数据泄露版本）")
    print("-" * 50)
    print("""
    ⚠️  数据泄露防护机制:
    ┌─────────────────────────────────────────────────────────────┐
    │  1. 先分离特征(X)和目标(y)                                   │
    │  2. 先划分训练集/测试集                                       │
    │  3. 只在训练集上fit所有转换器(Encoder/Scaler/Binner)         │
    │  4. 测试集使用训练集fit的转换器进行transform                 │
    │  5. 分箱边界只从训练集学习                                    │
    │  6. 类别不平衡处理只应用于训练集                              │
    └─────────────────────────────────────────────────────────────┘
    """)
    
    preprocessor = DataPreprocessor(random_state=random_state)
    
    categorical_columns = ['Geography', 'Gender']
    continuous_columns = ['CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'EstimatedSalary']
    
    available_categorical = [col for col in categorical_columns if col in df.columns]
    available_continuous = [col for col in continuous_columns if col in df.columns]
    
    print(f"    类别特征列: {available_categorical}")
    print(f"    连续特征列: {available_continuous}")
    
    preprocess_result = preprocessor.preprocess_pipeline(
        df,
        target_column=target_column,
        categorical_columns=available_categorical,
        continuous_columns=available_continuous,
        test_size=test_size,
        sampling_strategy=sampling_strategy,
        encoding_method=encoding_method,
        binning_strategy=binning_strategy,
        n_bins=n_bins,
        apply_binning=apply_binning,
        stratify=True,
        apply_interactions=apply_interactions,
        apply_advanced_features=apply_advanced_features,
        custom_interactions=custom_interactions
    )
    
    X_train = preprocess_result['X_train']
    X_test = preprocess_result['X_test']
    y_train = preprocess_result['y_train']
    y_test = preprocess_result['y_test']
    feature_names = preprocess_result['feature_names']
    
    print(f"\n[预处理完成] 最终数据形状:")
    print(f"    训练集（采样后）: {X_train.shape[0]} 样本, {X_train.shape[1]} 特征")
    print(f"    测试集: {X_test.shape[0]} 样本, {X_test.shape[1]} 特征")
    print(f"    特征列表: {feature_names}")
    
    print("\n[3/6] 初始化模型...")
    print("-" * 50)
    
    dt_model = DecisionTreeModel(random_state=random_state)
    svm_model = SVMModel(random_state=random_state)
    mlp_model = MLPModel(random_state=random_state)
    
    models = {
        'Decision Tree': dt_model,
        'Support Vector Machine': svm_model,
        'Multi-Layer Perceptron': mlp_model
    }
    
    print(f"    已初始化模型: {list(models.keys())}")
    print(f"    所有模型使用统一随机种子: {random_state}")
    
    print("\n[4/6] 训练模型与交叉验证...")
    print("-" * 50)
    
    evaluator = ModelEvaluator(random_state=random_state)
    cv_results = {}
    
    for name, model in models.items():
        print(f"\n{'='*50}")
        print(f"训练模型: {name}")
        print(f"{'='*50}")
        
        if use_grid_search:
            print(f"\n    执行 GridSearchCV 超参数搜索...")
            print(f"    这可能需要一些时间，请耐心等待...")
            param_grid = model.get_default_param_grid()
            print(f"    搜索参数空间: {param_grid}")
            model.grid_search(X_train, y_train, param_grid, cv=cv_folds, scoring='roc_auc')
            print(f"    最优参数: {model.best_params_}")
        else:
            print(f"\n    使用默认参数训练模型...")
            model.fit(X_train, y_train)
            print(f"    训练完成!")
        
        print(f"\n    执行 {cv_folds}-折分层交叉验证...")
        cv_result = evaluator.k_fold_cross_validation(
            model.model, X_train, y_train, cv=cv_folds
        )
        cv_results[name] = cv_result
        
        acc_mean = cv_result.get('accuracy', {}).get('mean', 0)
        acc_std = cv_result.get('accuracy', {}).get('std', 0)
        auc_mean = cv_result.get('roc_auc', {}).get('mean', 0) if cv_result.get('roc_auc') else 0
        
        print(f"\n    交叉验证结果:")
        print(f"        Accuracy: {acc_mean:.4f} (+/- {acc_std:.4f})")
        if auc_mean > 0:
            print(f"        ROC AUC: {auc_mean:.4f}")
        
        print(f"\n    在测试集上评估模型...")
        evaluator.evaluate_model(model, X_test, y_test, model_name=name)
        print(f"    评估完成!")
    
    print("\n[5/6] 模型性能对比...")
    print("-" * 50)
    
    comparison_df = evaluator.compare_models()
    
    print("\n" + "=" * 70)
    print("模型性能对比表")
    print("=" * 70)
    print(comparison_df.to_string(index=False))
    print("=" * 70)
    
    print("\n[5.5/6] 预测置信度分析...")
    print("-" * 50)
    
    confidence_results = {}
    
    for name, model in models.items():
        print(f"\n{'='*70}")
        print(f"[{name}] 预测置信度分析报告")
        print(f"{'='*70}")
        
        try:
            summary, df = model.print_confidence_summary(X_test, threshold=0.5, max_examples=3)
            confidence_results[name] = {
                'summary': summary,
                'predictions_df': df
            }
            
            print(f"\n    [预测置信度数据保存]")
            output_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'results')
            os.makedirs(output_dir, exist_ok=True)
            
            csv_path = os.path.join(output_dir, f'{name.replace(" ", "_")}_predictions_with_confidence.csv')
            df.to_csv(csv_path, index=False, encoding='utf-8-sig')
            print(f"        ✓ 已保存预测置信度详情: {csv_path}")
            
        except Exception as e:
            print(f"\n    ⚠️  预测置信度分析失败: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "=" * 70)
    print("预测置信度综合分析")
    print("=" * 70)
    
    high_confidence_churn_total = 0
    high_confidence_stay_total = 0
    low_confidence_total = 0
    
    for name, result in confidence_results.items():
        summary = result.get('summary', {})
        hc_churn = summary.get('high_confidence_churn', 0)
        hc_stay = summary.get('high_confidence_stay', 0)
        lc = summary.get('low_confidence_churn', 0) + summary.get('low_confidence_stay', 0)
        
        high_confidence_churn_total += hc_churn
        high_confidence_stay_total += hc_stay
        low_confidence_total += lc
        
        print(f"\n  {name}:")
        print(f"    高置信度流失客户: {hc_churn} 人")
        print(f"    高置信度留存客户: {hc_stay} 人")
        print(f"    低置信度预测: {lc} 人")
    
    print(f"\n  综合统计:")
    print(f"    高置信度流失客户总数: {high_confidence_churn_total} 人")
    print(f"    高置信度留存客户总数: {high_confidence_stay_total} 人")
    print(f"    低置信度预测总数: {low_confidence_total} 人")
    
    print("\n  💡 关键业务洞察:")
    if high_confidence_churn_total > 0:
        print(f"     • 发现 {high_confidence_churn_total} 名高置信度流失客户，建议优先进行挽留措施")
    if low_confidence_total > 0:
        print(f"     • 有 {low_confidence_total} 名客户预测结果不确定，建议：")
        print(f"       - 收集更多特征数据")
        print(f"       - 人工审核这些客户的情况")
        print(f"       - 这些客户可能处于"摇摆"状态，需要重点关注")
    
    print("\n[6/6] 生成可视化分析报告...")
    print("-" * 50)
    
    visualizer = Visualizer(figsize=(12, 8), dpi=100)
    
    output_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'results')
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n    结果输出目录: {output_dir}")
    
    try:
        fig1, axes1 = plt.subplots(1, 3, figsize=(18, 6))
        for idx, (name, data) in enumerate(evaluator.metrics_history.items()):
            if idx < 3:
                visualizer.plot_confusion_matrix(
                    data['confusion_matrix'], 
                    name, 
                    ax=axes1[idx]
                )
        plt.tight_layout()
        cm_path = os.path.join(output_dir, 'confusion_matrices.png')
        plt.savefig(cm_path, dpi=100, bbox_inches='tight')
        plt.close(fig1)
        print(f"    ✓ 已保存: confusion_matrices.png")
    except Exception as e:
        print(f"    ✗ 保存混淆矩阵失败: {e}")
    
    try:
        roc_data_dict = {}
        pr_data_dict = {}
        for name, data in evaluator.metrics_history.items():
            roc_data_dict[name] = data['roc_data']
            pr_data_dict[name] = data['pr_data']
        
        fig2, axes2 = plt.subplots(1, 2, figsize=(16, 7))
        visualizer.plot_roc_curve(roc_data_dict, ax=axes2[0])
        visualizer.plot_precision_recall_curve(pr_data_dict, ax=axes2[1])
        plt.tight_layout()
        roc_path = os.path.join(output_dir, 'roc_pr_curves.png')
        plt.savefig(roc_path, dpi=100, bbox_inches='tight')
        plt.close(fig2)
        print(f"    ✓ 已保存: roc_pr_curves.png")
    except Exception as e:
        print(f"    ✗ 保存ROC曲线失败: {e}")
    
    try:
        fig3, ax3 = plt.subplots(figsize=(12, 7))
        visualizer.plot_metrics_comparison(comparison_df, ax=ax3)
        plt.tight_layout()
        metrics_path = os.path.join(output_dir, 'metrics_comparison.png')
        plt.savefig(metrics_path, dpi=100, bbox_inches='tight')
        plt.close(fig3)
        print(f"    ✓ 已保存: metrics_comparison.png")
    except Exception as e:
        print(f"    ✗ 保存指标对比图失败: {e}")
    
    try:
        fig4, ax4 = plt.subplots(figsize=(12, 7))
        visualizer.plot_cv_results(cv_results, ax=ax4)
        plt.tight_layout()
        cv_path = os.path.join(output_dir, 'cv_results.png')
        plt.savefig(cv_path, dpi=100, bbox_inches='tight')
        plt.close(fig4)
        print(f"    ✓ 已保存: cv_results.png")
    except Exception as e:
        print(f"    ✗ 保存交叉验证结果图失败: {e}")
    
    try:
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
            fi_path = os.path.join(output_dir, 'feature_importance.png')
            plt.savefig(fi_path, dpi=100, bbox_inches='tight')
            plt.close(fig5)
            print(f"    ✓ 已保存: feature_importance.png")
    except Exception as e:
        print(f"    ✗ 保存特征重要性图失败: {e}")
    
    print("\n" + "=" * 70)
    print("分析完成!")
    print("=" * 70)
    
    print("\n" + "=" * 70)
    print("算法适用场景分析")
    print("=" * 70)
    
    print("""
┌─────────────────────────────────────────────────────────────────────┐
│ 1. 决策树 (Decision Tree)                                             │
├─────────────────────────────────────────────────────────────────────┤
│  ✅ 优势:                                                              │
│     • 可解释性极强，可以可视化决策过程                                  │
│     • 能处理非线性关系                                                 │
│     • 可以输出特征重要性，帮助理解业务因素                              │
│     • 不需要特征标准化                                                 │
│                                                                      │
│  ❌ 劣势:                                                              │
│     • 容易过拟合，对训练数据噪声敏感                                    │
│     • 不稳定，小的数据变化可能导致完全不同的树结构                      │
│     • 可能创建有偏的树（如果某些类别占主导）                            │
│                                                                      │
│  🎯 最佳适用场景:                                                       │
│     • 需要模型可解释性（合规要求、业务理解）                           │
│     • 初步特征选择阶段                                                 │
│     • 需要向业务人员解释模型决策过程                                   │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│ 2. 支持向量机 (SVM - Support Vector Machine)                          │
├─────────────────────────────────────────────────────────────────────┤
│  ✅ 优势:                                                              │
│     • 在高维空间中效果很好                                             │
│     • 对过拟合有较好的鲁棒性                                           │
│     • 核函数技巧能处理复杂的非线性关系                                  │
│     • 基于结构风险最小化，泛化能力较强                                 │
│                                                                      │
│  ❌ 劣势:                                                              │
│     • 训练时间长（O(n²)复杂度）                                       │
│     • 对大规模数据不友好                                               │
│     • 可解释性差，是"黑盒"模型                                        │
│     • 对特征缩放非常敏感                                               │
│                                                                      │
│  🎯 最佳适用场景:                                                       │
│     • 特征维度很高的数据集                                             │
│     • 样本数量适中（几千到几万）                                       │
│     • 决策边界复杂的情况                                               │
│     • 计算资源充足时                                                   │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│ 3. 多层感知机 (MLP - Multi-Layer Perceptron)                         │
├─────────────────────────────────────────────────────────────────────┤
│  ✅ 优势:                                                              │
│     • 能学习非常复杂的非线性模式                                       │
│     • 对大数据集表现良好                                               │
│     • 可以通过增加层数/神经元提高表达能力                              │
│     • 端到端学习，不需要手动特征工程                                   │
│                                                                      │
│  ❌ 劣势:                                                              │
│     • 完全黑盒，无法解释决策过程                                       │
│     • 需要大量数据才能训练好                                          │
│     • 对超参数非常敏感                                                 │
│     • 可能陷入局部最优                                                 │
│     • 训练时间长，计算资源消耗大                                       │
│                                                                      │
│  🎯 最佳适用场景:                                                       │
│     • 大型数据集（几万样本以上）                                       │
│     • 追求最高预测准确率                                              │
│     • 模型可解释性不是首要关注点                                       │
│     • 有充足的计算资源（GPU加速更佳）                                 │
└─────────────────────────────────────────────────────────────────────┘
""")
    
    print("\n" + "=" * 70)
    print("运行配置总结")
    print("=" * 70)
    print(f"""
    全局随机种子: {random_state}
    数据文件: {data_path if data_path else '生成的样本数据'}
    目标列: {target_column}
    测试集比例: {test_size}
    交叉验证折数: {cv_folds}
    采样策略: {sampling_strategy}
    编码方式: {encoding_method}
    启用分箱: {apply_binning}
    分箱策略: {binning_strategy}
    分箱数量: {n_bins}
    网格搜索: {'已启用' if use_grid_search else '未启用'}
    """)
    
    return {
        'models': models,
        'evaluator': evaluator,
        'comparison_df': comparison_df,
        'cv_results': cv_results,
        'feature_names': feature_names,
        'preprocess_result': preprocess_result,
        'random_state': random_state,
        'confidence_results': confidence_results
    }


if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(current_dir, 'Churn-Modelling-new.csv')
    
    if os.path.exists(data_path):
        print(f"发现数据文件: {data_path}")
    else:
        print(f"[警告] 未找到数据文件: {data_path}")
        print("将使用生成的样本数据进行演示")
        data_path = None
    
    print("\n" + "=" * 70)
    print("特征工程配置")
    print("=" * 70)
    print("""
二阶交互特征说明：
  二阶交互特征是指两个原始特征的组合，用于捕捉特征之间的非线性关系。
  
  预定义的有业务意义的交互特征：
  1. Age_Balance = Age × Balance
     → 年轻高余额客户 vs 老年高余额客户，流失行为可能不同
  
  2. IsActive_NumProducts = IsActiveMember × NumOfProducts
     → 活跃且产品少的客户可能更容易流失
  
  3. CreditScore_Balance = CreditScore × Balance
     → 信用好但余额高的客户可能更稳定
  
  4. Tenure_NumProducts = Tenure × NumOfProducts
     → 老客户且产品多的客户更忠诚
  
  5. Age_Tenure = Age × Tenure
     → 年轻新客户 vs 年老老客户，流失风险不同
  
  6. HasCrCard_IsActive = HasCrCard × IsActiveMember
     → 有信用卡且活跃的客户更稳定
  
  7. Age_NumProducts = Age × NumOfProducts
     → 不同年龄段对产品数量的敏感度不同
  
  8. Balance_EstimatedSalary = Balance / EstimatedSalary
     → 相对富裕程度，可能影响流失决策
  
  9. CreditScore_Age = CreditScore × Age
     → 不同年龄段的信用价值不同
  
  10. NumProducts_Balance = NumOfProducts × Balance
      → 产品多且余额高的客户是高价值客户
  
  11. IsActive_Age = IsActiveMember × Age
      → 不同年龄段的活跃程度影响不同
  
  12. Tenure_Balance = Tenure × Balance
      → 老客户高余额 vs 新客户高余额

高级特征：
  - Risk_Score: 基于业务规则的流失风险评分
  - Value_Score: 客户价值评分
  - Risk_Value_Ratio: 风险价值比
    """)
    print("=" * 70)
    
    results = run_churn_prediction_analysis(
        data_path=data_path,
        target_column='Exited',
        use_grid_search=False,
        cv_folds=5,
        sampling_strategy='combined',
        encoding_method='label',
        apply_binning=True,
        binning_strategy='quantile',
        n_bins=5,
        test_size=0.2,
        random_state=RANDOM_STATE,
        apply_interactions=True,
        apply_advanced_features=True,
        custom_interactions=None
    )
