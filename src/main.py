import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from logger_config import get_logger, configure_logger, LOGGER_AVAILABLE
except ImportError:
    LOGGER_AVAILABLE = False

try:
    from time_series_cv import TimeSeriesCrossValidator, ModelDriftMonitor
    TS_CV_AVAILABLE = True
except ImportError:
    TS_CV_AVAILABLE = False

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
    
    return seed


def generate_sample_data(n_samples=10000, random_state=42, add_timestamps=True):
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
    
    if add_timestamps:
        start_date = datetime(2022, 1, 1)
        df['TransactionDate'] = [
            start_date + timedelta(days=int(np.random.uniform(0, 365 * 2)))
            for _ in range(n_samples)
        ]
        df = df.sort_values('TransactionDate').reset_index(drop=True)
    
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


def load_data(data_path, logger=None):
    preprocessor = DataPreprocessor(random_state=RANDOM_STATE, logger=logger)
    df = preprocessor.load_data(data_path)
    
    if logger is not None:
        logger.info(f"数据加载完成 - 形状: {df.shape}")
        logger.info(f"原始列名: [已过滤，可通过 enable_sensitive_info=True 启用]")
    else:
        print(f"    数据加载完成: {df.shape[0]} 样本, {df.shape[1]} 特征")
    
    drop_columns = ['RowNumber', 'CustomerId', 'Surname', 'EB']
    existing_drop = [col for col in drop_columns if col in df.columns]
    
    if existing_drop:
        df = df.drop(columns=existing_drop, errors='ignore')
        if logger is not None:
            logger.info(f"已删除无关列: {existing_drop}")
        else:
            print(f"    [数据清洗] 已删除无关列: {existing_drop}")
    
    return df


def run_churn_prediction_analysis(
    data_path=None,
    target_column='Exited',
    use_grid_search=False,
    cv_folds=5,
    cv_method='time_series',
    max_train_size=None,
    gap=0,
    sampling_strategy='combined',
    encoding_method='label',
    apply_binning=True,
    binning_strategy='quantile',
    n_bins=5,
    test_size=0.2,
    random_state=RANDOM_STATE,
    apply_interactions=True,
    apply_advanced_features=True,
    custom_interactions=None,
    log_level='INFO',
    enable_sensitive_info=False,
    enable_detailed_logs=False,
    log_file=None,
    enable_drift_monitoring=True,
    drift_window_size=10,
    drift_threshold=0.1,
    performance_threshold=0.05,
    consecutive_decline_threshold=3,
    simulate_timestamps=True
):
    if LOGGER_AVAILABLE:
        logger = configure_logger(
            level=log_level,
            enable_console=True,
            log_file=log_file,
            enable_sensitive_info=enable_sensitive_info,
            enable_detailed_logs=enable_detailed_logs
        )
    else:
        logger = None
    
    set_global_random_seed(random_state)
    
    if logger is not None:
        logger.section("银行客户流失预测分析系统")
        logger.info(f"全局随机种子: {random_state}")
        logger.info(f"交叉验证方法: {'时间序列分割' if cv_method == 'time_series' else '分层K折'}")
        logger.info(f"漂移监控: {'已启用' if enable_drift_monitoring else '已禁用'}")
        logger.info(f"日志级别: {log_level}")
        logger.info(f"敏感信息输出: {'已启用' if enable_sensitive_info else '已禁用'}")
    else:
        print("\n" + "=" * 70)
        print("银行客户流失预测分析系统")
        print(f"全局随机种子: {random_state}")
        print(f"交叉验证方法: {'时间序列分割' if cv_method == 'time_series' else '分层K折'}")
        print(f"漂移监控: {'已启用' if enable_drift_monitoring else '已禁用'}")
        print("=" * 70)
    
    if data_path is None:
        if logger is not None:
            logger.step(1, 6, "生成样本数据")
        else:
            print("\n[1/6] 生成样本数据...")
        
        df = generate_sample_data(n_samples=10000, random_state=random_state)
        
        if logger is not None:
            logger.info(f"已生成样本数据: {df.shape[0]} 样本, {df.shape[1]} 特征")
        else:
            print(f"    已生成样本数据: {df.shape[0]} 样本, {df.shape[1]} 特征")
    else:
        if logger is not None:
            logger.step(1, 6, f"从文件加载数据: {data_path}")
        else:
            print(f"\n[1/6] 从文件加载数据: {data_path}")
        
        df = load_data(data_path, logger=logger)
        
        if logger is not None:
            logger.info(f"数据加载完成: {df.shape[0]} 样本, {df.shape[1]} 特征")
        else:
            print(f"    数据加载完成: {df.shape[0]} 样本, {df.shape[1]} 特征")
    
    if logger is not None:
        logger.step(2, 6, "数据预处理（无数据泄露版本）")
    else:
        print("\n[2/6] 数据预处理（无数据泄露版本）")
        print("-" * 50)
    
    preprocessor = DataPreprocessor(random_state=random_state, logger=logger)
    
    categorical_columns = ['Geography', 'Gender']
    continuous_columns = ['CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'EstimatedSalary']
    
    available_categorical = [col for col in categorical_columns if col in df.columns]
    available_continuous = [col for col in continuous_columns if col in df.columns]
    
    if logger is not None:
        logger.info(f"类别特征列: {available_categorical}")
        logger.info(f"连续特征列: {available_continuous}")
    else:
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
    
    if logger is not None:
        logger.step(3, 6, "初始化模型")
    else:
        print("\n[3/6] 初始化模型...")
        print("-" * 50)
    
    dt_model = DecisionTreeModel(random_state=random_state, logger=logger)
    svm_model = SVMModel(random_state=random_state, logger=logger)
    mlp_model = MLPModel(random_state=random_state, logger=logger)
    
    models = {
        'Decision Tree': dt_model,
        'Support Vector Machine': svm_model,
        'Multi-Layer Perceptron': mlp_model
    }
    
    if logger is not None:
        logger.info(f"已初始化模型: {list(models.keys())}")
    else:
        print(f"    已初始化模型: {list(models.keys())}")
        print(f"    所有模型使用统一随机种子: {random_state}")
    
    if logger is not None:
        logger.step(4, 6, "训练模型与交叉验证")
    else:
        print("\n[4/6] 训练模型与交叉验证...")
        print("-" * 50)
    
    evaluator = ModelEvaluator(random_state=random_state)
    cv_results = {}
    drift_monitors = {}
    
    if enable_drift_monitoring and TS_CV_AVAILABLE:
        if logger is not None:
            logger.info("初始化模型漂移监控器...")
        else:
            print(f"\n    初始化模型漂移监控器...")
        
        for name in models.keys():
            drift_monitors[name] = evaluator.create_drift_monitor(
                window_size=drift_window_size,
                drift_threshold=drift_threshold,
                performance_threshold=performance_threshold,
                consecutive_decline_threshold=consecutive_decline_threshold
            )
    
    for name, model in models.items():
        if logger is not None:
            logger.section(f"训练模型: {name}")
        else:
            print(f"\n{'='*50}")
            print(f"训练模型: {name}")
            print(f"{'='*50}")
        
        if use_grid_search:
            if logger is not None:
                logger.info("执行 GridSearchCV 超参数搜索...")
            else:
                print(f"\n    执行 GridSearchCV 超参数搜索...")
                print(f"    这可能需要一些时间，请耐心等待...")
            
            param_grid = model.get_default_param_grid()
            model.grid_search(X_train, y_train, param_grid, cv=cv_folds, scoring='roc_auc')
            
            if logger is not None:
                logger.info(f"最优参数: {model.best_params_}")
            else:
                print(f"    最优参数: {model.best_params_}")
        else:
            if logger is not None:
                logger.info("使用默认参数训练模型...")
            else:
                print(f"\n    使用默认参数训练模型...")
            
            model.fit(X_train, y_train)
            
            if logger is not None:
                logger.info("训练完成!")
            else:
                print(f"    训练完成!")
        
        if cv_method == 'time_series' and TS_CV_AVAILABLE:
            if logger is not None:
                logger.info(f"执行 {cv_folds}-折时间序列交叉验证（无数据泄露版本）...")
                logger.info("    ✓ 仅用历史窗口训练，未来窗口验证")
                logger.info("    ✓ 模拟真实部署时的前向预测")
            else:
                print(f"\n    执行 {cv_folds}-折时间序列交叉验证（无数据泄露版本）...")
                print(f"        ✓ 仅用历史窗口训练，未来窗口验证")
                print(f"        ✓ 模拟真实部署时的前向预测")
            
            cv_result = evaluator.time_series_cross_validation(
                model=model.model,
                X=X_train,
                y=y_train,
                n_splits=cv_folds,
                max_train_size=max_train_size,
                gap=gap,
                logger=logger
            )
            
            if logger is not None:
                logger.section("时间序列分割详情")
                for split_info in cv_result.get('split_info', []):
                    logger.info(f"    分割 {split_info['split']}: "
                               f"训练 [{split_info['train_start']}-{split_info['train_end']}] "
                               f"({split_info['train_size']}样本) -> "
                               f"验证 [{split_info['test_start']}-{split_info['test_end']}] "
                               f"({split_info['test_size']}样本)")
            else:
                print(f"\n    时间序列分割详情:")
                for split_info in cv_result.get('split_info', []):
                    print(f"        分割 {split_info['split']}: "
                         f"训练 [{split_info['train_start']}-{split_info['train_end']}] "
                         f"({split_info['train_size']}样本) -> "
                         f"验证 [{split_info['test_start']}-{split_info['test_end']}] "
                         f"({split_info['test_size']}样本)")
        else:
            if logger is not None:
                logger.info(f"执行 {cv_folds}-折分层交叉验证...")
            else:
                print(f"\n    执行 {cv_folds}-折分层交叉验证...")
            
            cv_result = evaluator.k_fold_cross_validation(
                model.model, X_train, y_train, cv=cv_folds
            )
        
        cv_results[name] = cv_result
        
        metrics = cv_result.get('metrics', {})
        acc_data = metrics.get('accuracy', {}) or cv_result.get('accuracy', {})
        acc_mean = acc_data.get('mean', 0) if isinstance(acc_data, dict) else np.mean(acc_data) if hasattr(acc_data, '__len__') else 0
        acc_std = acc_data.get('std', 0) if isinstance(acc_data, dict) else np.std(acc_data) if hasattr(acc_data, '__len__') else 0
        
        auc_data = metrics.get('roc_auc', {}) or cv_result.get('roc_auc', {})
        auc_mean = auc_data.get('mean', 0) if isinstance(auc_data, dict) else np.mean(auc_data) if hasattr(auc_data, '__len__') else 0
        
        if logger is not None:
            logger.info(f"交叉验证结果 - Accuracy: {acc_mean:.4f} (+/- {acc_std:.4f})")
            if auc_mean > 0:
                logger.info(f"交叉验证结果 - ROC AUC: {auc_mean:.4f}")
        else:
            print(f"\n    交叉验证结果:")
            print(f"        Accuracy: {acc_mean:.4f} (+/- {acc_std:.4f})")
            if auc_mean > 0:
                print(f"        ROC AUC: {auc_mean:.4f}")
        
        if logger is not None:
            logger.info("在测试集上评估模型...")
        else:
            print(f"\n    在测试集上评估模型...")
        
        eval_result = evaluator.evaluate_model(model, X_test, y_test, model_name=name)
        
        if enable_drift_monitoring and name in drift_monitors:
            if logger is not None:
                logger.info("设置漂移监控基线...")
            else:
                print(f"    设置漂移监控基线...")
            
            drift_monitors[name].set_baseline(
                metrics=eval_result['metrics'],
                X=X_train,
                y=y_train
            )
        
        if logger is not None:
            logger.info("评估完成!")
        else:
            print(f"    评估完成!")
    
    if enable_drift_monitoring and drift_monitors:
        if logger is not None:
            logger.step(5, 7, "模型漂移监控报告")
        else:
            print("\n[5/7] 模型漂移监控报告...")
            print("-" * 50)
        
        if logger is not None:
            logger.section("漂移监控配置")
            logger.info(f"    监控窗口大小: {drift_window_size}")
            logger.info(f"    数据漂移阈值: {drift_threshold}")
            logger.info(f"    性能下降阈值: {performance_threshold}")
            logger.info(f"    连续下降触发重训阈值: {consecutive_decline_threshold}")
        else:
            print(f"\n    漂移监控配置:")
            print(f"        监控窗口大小: {drift_window_size}")
            print(f"        数据漂移阈值: {drift_threshold}")
            print(f"        性能下降阈值: {performance_threshold}")
            print(f"        连续下降触发重训阈值: {consecutive_decline_threshold}")
        
        if logger is not None:
            logger.section("重训触发机制说明")
            logger.info("    当以下任一条件满足时，自动触发模型重训:")
            logger.info("    1. 预测准确率连续下降超过阈值")
            logger.info("    2. 特征分布发生显著漂移")
            logger.info("    3. 低置信度预测比例过高")
        else:
            print(f"\n    重训触发机制说明:")
            print(f"        当以下任一条件满足时，自动触发模型重训:")
            print(f"        1. 预测准确率连续下降超过阈值")
            print(f"        2. 特征分布发生显著漂移")
            print(f"        3. 低置信度预测比例过高")
    
    if logger is not None:
        logger.step(6, 7, "模型性能对比")
    else:
        print("\n[6/7] 模型性能对比...")
        print("-" * 50)
    
    comparison_df = evaluator.compare_models()
    
    if logger is not None:
        logger.section("模型性能对比表")
        logger.info(f"\n{comparison_df.to_string(index=False)}")
    else:
        print("\n" + "=" * 70)
        print("模型性能对比表")
        print("=" * 70)
        print(comparison_df.to_string(index=False))
        print("=" * 70)
    
    confidence_results = {}
    
    for name, model in models.items():
        if logger is not None:
            logger.section(f"[{name}] 预测置信度分析报告")
        else:
            print(f"\n{'='*70}")
            print(f"[{name}] 预测置信度分析报告")
            print(f"{'='*70}")
        
        try:
            summary, df = model.print_confidence_summary(X_test, threshold=0.5, max_examples=3)
            confidence_results[name] = {
                'summary': summary,
                'predictions_df': df
            }
            
            output_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'results')
            os.makedirs(output_dir, exist_ok=True)
            
            csv_path = os.path.join(output_dir, f'{name.replace(" ", "_")}_predictions_with_confidence.csv')
            df.to_csv(csv_path, index=False, encoding='utf-8-sig')
            
            if logger is not None:
                logger.info(f"已保存预测置信度详情: {csv_path}")
            else:
                print(f"\n    [预测置信度数据保存]")
                print(f"        ✓ 已保存预测置信度详情: {csv_path}")
            
        except Exception as e:
            if logger is not None:
                logger.warning(f"预测置信度分析失败: {e}")
            else:
                print(f"\n    ⚠️  预测置信度分析失败: {e}")
    
    if logger is not None:
        logger.section("预测置信度综合分析")
    else:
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
        
        if logger is not None:
            logger.info(f"{name}: 高置信度流失={hc_churn}, 高置信度留存={hc_stay}, 低置信度={lc}")
        else:
            print(f"\n  {name}:")
            print(f"    高置信度流失客户: {hc_churn} 人")
            print(f"    高置信度留存客户: {hc_stay} 人")
            print(f"    低置信度预测: {lc} 人")
    
    if logger is not None:
        logger.info(f"综合统计: 高置信度流失总数={high_confidence_churn_total}, 高置信度留存总数={high_confidence_stay_total}, 低置信度总数={low_confidence_total}")
    else:
        print(f"\n  综合统计:")
        print(f"    高置信度流失客户总数: {high_confidence_churn_total} 人")
        print(f"    高置信度留存客户总数: {high_confidence_stay_total} 人")
        print(f"    低置信度预测总数: {low_confidence_total} 人")
    
    if logger is not None:
        if high_confidence_churn_total > 0:
            logger.info(f"关键业务洞察: 发现 {high_confidence_churn_total} 名高置信度流失客户，建议优先进行挽留措施")
        if low_confidence_total > 0:
            logger.info(f"关键业务洞察: 有 {low_confidence_total} 名客户预测结果不确定，建议进一步分析")
    else:
        print("\n  💡 关键业务洞察:")
        if high_confidence_churn_total > 0:
            print(f"     • 发现 {high_confidence_churn_total} 名高置信度流失客户，建议优先进行挽留措施")
        if low_confidence_total > 0:
            print(f"     • 有 {low_confidence_total} 名客户预测结果不确定，建议：")
            print(f"       - 收集更多特征数据")
            print(f"       - 人工审核这些客户的情况")
            print(f"       - 这些客户可能处于\"摇摆\"状态，需要重点关注")
    
    if logger is not None:
        logger.step(6, 6, "生成可视化分析报告")
    else:
        print("\n[6/6] 生成可视化分析报告...")
        print("-" * 50)
    
    visualizer = Visualizer(figsize=(12, 8), dpi=100)
    
    output_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'results')
    os.makedirs(output_dir, exist_ok=True)
    
    if logger is not None:
        logger.info(f"结果输出目录: {output_dir}")
    else:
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
        
        if logger is not None:
            logger.success("已保存: confusion_matrices.png")
        else:
            print(f"    ✓ 已保存: confusion_matrices.png")
    except Exception as e:
        if logger is not None:
            logger.error(f"保存混淆矩阵失败: {e}")
        else:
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
        
        if logger is not None:
            logger.success("已保存: roc_pr_curves.png")
        else:
            print(f"    ✓ 已保存: roc_pr_curves.png")
    except Exception as e:
        if logger is not None:
            logger.error(f"保存ROC曲线失败: {e}")
        else:
            print(f"    ✗ 保存ROC曲线失败: {e}")
    
    try:
        fig3, ax3 = plt.subplots(figsize=(12, 7))
        visualizer.plot_metrics_comparison(comparison_df, ax=ax3)
        plt.tight_layout()
        metrics_path = os.path.join(output_dir, 'metrics_comparison.png')
        plt.savefig(metrics_path, dpi=100, bbox_inches='tight')
        plt.close(fig3)
        
        if logger is not None:
            logger.success("已保存: metrics_comparison.png")
        else:
            print(f"    ✓ 已保存: metrics_comparison.png")
    except Exception as e:
        if logger is not None:
            logger.error(f"保存指标对比图失败: {e}")
        else:
            print(f"    ✗ 保存指标对比图失败: {e}")
    
    try:
        fig4, ax4 = plt.subplots(figsize=(12, 7))
        visualizer.plot_cv_results(cv_results, ax=ax4)
        plt.tight_layout()
        cv_path = os.path.join(output_dir, 'cv_results.png')
        plt.savefig(cv_path, dpi=100, bbox_inches='tight')
        plt.close(fig4)
        
        if logger is not None:
            logger.success("已保存: cv_results.png")
        else:
            print(f"    ✓ 已保存: cv_results.png")
    except Exception as e:
        if logger is not None:
            logger.error(f"保存交叉验证结果图失败: {e}")
        else:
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
            
            if logger is not None:
                logger.success("已保存: feature_importance.png")
            else:
                print(f"    ✓ 已保存: feature_importance.png")
    except Exception as e:
        if logger is not None:
            logger.error(f"保存特征重要性图失败: {e}")
        else:
            print(f"    ✗ 保存特征重要性图失败: {e}")
    
    if logger is not None:
        logger.section("分析完成!")
    else:
        print("\n" + "=" * 70)
        print("分析完成!")
        print("=" * 70)
    
    if logger is not None:
        logger.section("运行配置总结")
        logger.info(f"全局随机种子: {random_state}")
        logger.info(f"数据文件: {data_path if data_path else '生成的样本数据'}")
        logger.info(f"目标列: {target_column}")
        logger.info(f"测试集比例: {test_size}")
        logger.info(f"交叉验证折数: {cv_folds}")
        logger.info(f"采样策略: {sampling_strategy}")
        logger.info(f"编码方式: {encoding_method}")
        logger.info(f"启用分箱: {apply_binning}")
        logger.info(f"网格搜索: {'已启用' if use_grid_search else '未启用'}")
    else:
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
        'confidence_results': confidence_results,
        'logger': logger if LOGGER_AVAILABLE else None
    }


if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(current_dir, 'Churn-Modelling-new.csv')
    
    if LOGGER_AVAILABLE:
        logger = get_logger()
    else:
        logger = None
    
    if os.path.exists(data_path):
        if logger is not None:
            logger.info(f"发现数据文件: {data_path}")
        else:
            print(f"发现数据文件: {data_path}")
    else:
        if logger is not None:
            logger.warning(f"未找到数据文件: {data_path}，将使用生成的样本数据进行演示")
        else:
            print(f"[警告] 未找到数据文件: {data_path}")
            print("将使用生成的样本数据进行演示")
        data_path = None
    
    if logger is not None:
        logger.section("特征工程配置")
        logger.info("二阶交互特征和高级特征已启用")
    else:
        print("\n" + "=" * 70)
        print("特征工程配置")
        print("=" * 70)
        print("""
二阶交互特征和高级特征已启用。
详细说明请参考代码文档。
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
        custom_interactions=None,
        log_level='INFO',
        enable_sensitive_info=False,
        enable_detailed_logs=False,
        log_file=None
    )
