import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, cohen_kappa_score
)
from collections import deque
import warnings
warnings.filterwarnings('ignore')


class TimeSeriesCrossValidator:
    """
    时间序列交叉验证器
    
    关键特性：
    1. 仅使用历史窗口训练，未来窗口验证
    2. 模拟真实部署时的前向预测
    3. 避免数据泄露（未来数据不会出现在训练集中）
    """
    
    def __init__(
        self,
        n_splits=5,
        max_train_size=None,
        min_train_size=None,
        gap=0,
        random_state=42
    ):
        self.n_splits = n_splits
        self.max_train_size = max_train_size
        self.min_train_size = min_train_size
        self.gap = gap
        self.random_state = random_state
        
        self.tscv = TimeSeriesSplit(
            n_splits=n_splits,
            max_train_size=max_train_size,
            gap=gap
        )
    
    def get_splits(self, X, y=None, timestamps=None):
        """
        获取时间序列分割
        
        关键逻辑修正：
        当提供 timestamps 时：
        1. 先通过 np.argsort(timestamps) 得到按时间排序的原始数据索引
        2. 在排序后的"逻辑位置"上使用 TimeSeriesSplit 分割
        3. 将分割结果映射回原始数据的索引
        
        这样确保：
        - 训练窗口始终是历史数据（时间上更早）
        - 验证窗口始终是未来数据（时间上更晚）
        - 不会因为原始数据未排序而导致时间顺序混乱
        
        参数:
            X: 特征数据（用于获取样本数量）
            y: 标签（可选，用于兼容性）
            timestamps: 时间戳数组（可选，如果提供则按时间排序）
        
        返回:
            生成器，产生 (train_idx, test_idx) - 原始数据的索引
        """
        if timestamps is not None:
            timestamps = np.asarray(timestamps)
            
            sorted_indices = np.argsort(timestamps)
            
            n_samples = len(timestamps)
            
            for train_pos, test_pos in self.tscv.split(np.arange(n_samples)):
                train_idx = sorted_indices[train_pos]
                test_idx = sorted_indices[test_pos]
                
                train_timestamps = timestamps[train_idx]
                test_timestamps = timestamps[test_idx]
                
                assert train_timestamps.max() <= test_timestamps.min(), \
                    "时间序列分割错误：训练窗口包含比验证窗口更晚的数据"
                
                yield train_idx, test_idx
        else:
            for train_idx, test_idx in self.tscv.split(X):
                yield train_idx, test_idx
    
    def cross_validate(
        self,
        model,
        X,
        y,
        timestamps=None,
        scoring=None,
        fit_params=None,
        preprocessor=None,
        logger=None
    ):
        """
        时间序列交叉验证
        
        关键特性：
        1. 每个分割中，仅用历史数据训练，未来数据验证
        2. 如果提供 preprocessor，则在每个分割中重新 fit（避免数据泄露）
        3. 记录每个分割的详细指标
        
        参数:
            model: 模型对象
            X: 原始特征数据
            y: 标签
            timestamps: 时间戳数组（可选）
            scoring: 评分指标列表
            fit_params: 模型 fit 参数
            preprocessor: 数据预处理器（可选）
            logger: 日志对象（可选）
        
        返回:
            交叉验证结果字典
        """
        if scoring is None:
            scoring = ['accuracy', 'precision_weighted', 'recall_weighted', 
                       'f1_weighted', 'roc_auc', 'kappa']
        
        if fit_params is None:
            fit_params = {}
        
        results = {
            'splits': [],
            'metrics': {},
            'split_info': []
        }
        
        split_number = 1
        for train_idx, test_idx in self.get_splits(X, y, timestamps):
            if logger is not None:
                logger.info(f"\n    [时间序列分割 {split_number}/{self.n_splits}]")
                
                if timestamps is not None:
                    train_timestamps = np.asarray(timestamps)[train_idx]
                    test_timestamps = np.asarray(timestamps)[test_idx]
                    
                    train_time_min = train_timestamps.min()
                    train_time_max = train_timestamps.max()
                    test_time_min = test_timestamps.min()
                    test_time_max = test_timestamps.max()
                    
                    logger.info(f"        训练窗口: {len(train_idx)} 样本")
                    logger.info(f"            时间范围: {train_time_min} 到 {train_time_max}")
                    logger.info(f"        验证窗口: {len(test_idx)} 样本")
                    logger.info(f"            时间范围: {test_time_min} 到 {test_time_max}")
                    
                    assert train_time_max <= test_time_min, \
                        "时间顺序错误：训练窗口包含比验证窗口更晚的数据"
                else:
                    logger.info(f"        训练窗口: 索引 {train_idx[0]} - {train_idx[-1]} (共 {len(train_idx)} 样本)")
                    logger.info(f"        验证窗口: 索引 {test_idx[0]} - {test_idx[-1]} (共 {len(test_idx)} 样本)")
            
            if preprocessor is not None:
                X_train_raw = X.iloc[train_idx] if hasattr(X, 'iloc') else X[train_idx]
                X_test_raw = X.iloc[test_idx] if hasattr(X, 'iloc') else X[test_idx]
                y_train = y.iloc[train_idx] if hasattr(y, 'iloc') else y[train_idx]
                y_test = y.iloc[test_idx] if hasattr(y, 'iloc') else y[test_idx]
                
                preprocessor.fit(X_train_raw, y_train)
                X_train = preprocessor.transform(X_train_raw)
                X_test = preprocessor.transform(X_test_raw)
            else:
                X_train = X.iloc[train_idx] if hasattr(X, 'iloc') else X[train_idx]
                X_test = X.iloc[test_idx] if hasattr(X, 'iloc') else X[test_idx]
                y_train = y.iloc[train_idx] if hasattr(y, 'iloc') else y[train_idx]
                y_test = y.iloc[test_idx] if hasattr(y, 'iloc') else y[test_idx]
            
            if hasattr(model, 'clone'):
                model_clone = model.clone()
            else:
                from sklearn.base import clone
                model_clone = clone(model)
            
            model_clone.fit(X_train, y_train, **fit_params)
            
            y_pred = model_clone.predict(X_test)
            
            try:
                y_prob = model_clone.predict_proba(X_test)
                if len(y_prob.shape) == 2:
                    y_prob = y_prob[:, 1]
            except:
                y_prob = None
            
            split_metrics = self._calculate_metrics(y_test, y_pred, y_prob)
            
            split_data = {
                'split_number': split_number,
                'train_idx': train_idx,
                'test_idx': test_idx,
                'train_size': len(train_idx),
                'test_size': len(test_idx),
                'metrics': split_metrics,
                'y_true': y_test,
                'y_pred': y_pred,
                'y_prob': y_prob
            }
            
            if timestamps is not None:
                train_timestamps_arr = np.asarray(timestamps)[train_idx]
                test_timestamps_arr = np.asarray(timestamps)[test_idx]
                split_data['train_time_min'] = train_timestamps_arr.min()
                split_data['train_time_max'] = train_timestamps_arr.max()
                split_data['test_time_min'] = test_timestamps_arr.min()
                split_data['test_time_max'] = test_timestamps_arr.max()
            
            results['splits'].append(split_data)
            
            if logger is not None:
                metrics_str = ", ".join([f"{k}: {v:.4f}" for k, v in split_metrics.items() if v is not None])
                logger.info(f"        验证指标: {metrics_str}")
            
            split_number += 1
        
        for metric in scoring:
            if metric == 'accuracy':
                scores = [s['metrics'].get('accuracy') for s in results['splits']]
            elif metric == 'precision_weighted':
                scores = [s['metrics'].get('precision_weighted') for s in results['splits']]
            elif metric == 'recall_weighted':
                scores = [s['metrics'].get('recall_weighted') for s in results['splits']]
            elif metric == 'f1_weighted':
                scores = [s['metrics'].get('f1_weighted') for s in results['splits']]
            elif metric == 'roc_auc':
                scores = [s['metrics'].get('roc_auc') for s in results['splits']]
            elif metric == 'kappa':
                scores = [s['metrics'].get('kappa') for s in results['splits']]
            else:
                continue
            
            scores = [s for s in scores if s is not None]
            if scores:
                results['metrics'][metric] = {
                    'scores': scores,
                    'mean': np.mean(scores),
                    'std': np.std(scores),
                    'min': np.min(scores),
                    'max': np.max(scores),
                    'trend': self._calculate_trend(scores)
                }
        
        split_info_list = []
        has_timestamps = timestamps is not None
        
        for i, s in enumerate(results['splits']):
            info = {
                'split': i + 1,
                'train_size': s['train_size'],
                'test_size': s['test_size'],
                'train_start': s['train_idx'][0],
                'train_end': s['train_idx'][-1],
                'test_start': s['test_idx'][0],
                'test_end': s['test_idx'][-1]
            }
            
            if has_timestamps and 'train_time_min' in s:
                info['train_time_range'] = f"{s['train_time_min']} to {s['train_time_max']}"
                info['test_time_range'] = f"{s['test_time_min']} to {s['test_time_max']}"
                info['train_time_min'] = s['train_time_min']
                info['train_time_max'] = s['train_time_max']
                info['test_time_min'] = s['test_time_min']
                info['test_time_max'] = s['test_time_max']
            
            split_info_list.append(info)
        
        results['split_info'] = split_info_list
        
        return results
    
    def _calculate_metrics(self, y_true, y_pred, y_prob=None):
        """计算评估指标"""
        metrics = {}
        
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision_weighted'] = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        metrics['recall_weighted'] = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        metrics['f1_weighted'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        metrics['kappa'] = cohen_kappa_score(y_true, y_pred)
        
        if y_prob is not None:
            try:
                metrics['roc_auc'] = roc_auc_score(y_true, y_prob)
            except:
                metrics['roc_auc'] = None
        
        return metrics
    
    def _calculate_trend(self, scores):
        """
        计算性能趋势
        
        返回:
            'improving': 性能提升
            'stable': 性能稳定
            'declining': 性能下降
        """
        if len(scores) < 2:
            return 'insufficient_data'
        
        first_half = scores[:len(scores)//2]
        second_half = scores[len(scores)//2:]
        
        first_mean = np.mean(first_half)
        second_mean = np.mean(second_half)
        
        diff = second_mean - first_mean
        relative_diff = diff / (abs(first_mean) + 1e-8)
        
        if relative_diff > 0.02:
            return 'improving'
        elif relative_diff < -0.02:
            return 'declining'
        else:
            return 'stable'


class ModelDriftMonitor:
    """
    模型漂移监控器
    
    关键特性：
    1. 监控预测准确率趋势
    2. 检测数据分布漂移（PSI）
    3. 当性能持续下降时自动触发重训
    """
    
    def __init__(
        self,
        window_size=10,
        drift_threshold=0.1,
        performance_threshold=0.05,
        consecutive_decline_threshold=3,
        psi_threshold=0.25,
        random_state=42
    ):
        self.window_size = window_size
        self.drift_threshold = drift_threshold
        self.performance_threshold = performance_threshold
        self.consecutive_decline_threshold = consecutive_decline_threshold
        self.psi_threshold = psi_threshold
        self.random_state = random_state
        
        self.performance_history = deque(maxlen=window_size * 2)
        self.prediction_history = deque(maxlen=window_size * 2)
        self.feature_distribution_history = {}
        self.baseline_metrics = None
        self.baseline_distribution = None
        self.consecutive_declines = 0
        self.retrain_triggered = False
        self.retrain_count = 0
    
    def set_baseline(self, metrics, X=None, y=None, predictions=None):
        """
        设置基线（训练完成后调用）
        
        参数:
            metrics: 基线性能指标字典
            X: 训练数据特征（用于分布基线）
            y: 训练标签
            predictions: 预测结果
        """
        self.baseline_metrics = metrics.copy()
        
        if X is not None:
            self.baseline_distribution = self._calculate_distribution_stats(X)
        
        self.consecutive_declines = 0
        self.retrain_triggered = False
        
        return {
            'baseline_set': True,
            'baseline_metrics': metrics
        }
    
    def _calculate_distribution_stats(self, X):
        """计算特征分布统计"""
        stats = {}
        
        if hasattr(X, 'columns'):
            for col in X.columns:
                col_data = X[col].dropna()
                if len(col_data) > 0:
                    stats[col] = {
                        'mean': col_data.mean(),
                        'std': col_data.std(),
                        'min': col_data.min(),
                        'max': col_data.max(),
                        'median': col_data.median(),
                        'q25': col_data.quantile(0.25),
                        'q75': col_data.quantile(0.75)
                    }
        else:
            for i in range(X.shape[1]):
                col_data = X[:, i]
                col_data = col_data[~np.isnan(col_data)]
                if len(col_data) > 0:
                    stats[f'feature_{i}'] = {
                        'mean': np.mean(col_data),
                        'std': np.std(col_data),
                        'min': np.min(col_data),
                        'max': np.max(col_data),
                        'median': np.median(col_data),
                        'q25': np.percentile(col_data, 25),
                        'q75': np.percentile(col_data, 75)
                    }
        
        return stats
    
    def calculate_psi(self, expected, actual, buckets=10):
        """
        计算 PSI (Population Stability Index)
        
        PSI < 0.1: 分布稳定
        0.1 <= PSI < 0.25: 轻微漂移
        PSI >= 0.25: 显著漂移
        """
        try:
            expected = np.array(expected).flatten()
            actual = np.array(actual).flatten()
            
            expected = expected[~np.isnan(expected)]
            actual = actual[~np.isnan(actual)]
            
            if len(expected) == 0 or len(actual) == 0:
                return 0.0
            
            breaks = np.percentile(expected, np.linspace(0, 100, buckets + 1))
            breaks = np.unique(breaks)
            
            expected_counts = np.histogram(expected, bins=breaks)[0] + 1e-10
            actual_counts = np.histogram(actual, bins=breaks)[0] + 1e-10
            
            expected_ratio = expected_counts / expected_counts.sum()
            actual_ratio = actual_counts / actual_counts.sum()
            
            psi = np.sum((actual_ratio - expected_ratio) * np.log(actual_ratio / expected_ratio))
            
            return psi
        except:
            return 0.0
    
    def check_data_drift(self, X_new):
        """
        检查数据分布漂移
        
        返回:
            drift_report: 漂移检测报告
        """
        if self.baseline_distribution is None:
            return {
                'drift_detected': False,
                'reason': 'No baseline distribution set'
            }
        
        current_distribution = self._calculate_distribution_stats(X_new)
        
        drift_report = {
            'drift_detected': False,
            'features': {},
            'max_psi': 0.0,
            'severity': 'none'
        }
        
        if hasattr(X_new, 'columns'):
            for col in X_new.columns:
                if col in self.baseline_distribution:
                    try:
                        baseline_col = X_new[col].dropna() if hasattr(X_new[col], 'dropna') else X_new[col]
                        
                        baseline_stats = self.baseline_distribution[col]
                        current_stats = current_distribution.get(col, {})
                        
                        mean_shift = abs(current_stats.get('mean', 0) - baseline_stats.get('mean', 0))
                        std_ratio = current_stats.get('std', 1) / (baseline_stats.get('std', 1) + 1e-8)
                        
                        if baseline_stats.get('std', 0) > 0:
                            normalized_shift = mean_shift / baseline_stats['std']
                        else:
                            normalized_shift = 0
                        
                        drift_report['features'][col] = {
                            'mean_shift': mean_shift,
                            'normalized_shift': normalized_shift,
                            'std_ratio': std_ratio,
                            'baseline_mean': baseline_stats.get('mean'),
                            'current_mean': current_stats.get('mean')
                        }
                        
                        if normalized_shift > self.drift_threshold:
                            drift_report['drift_detected'] = True
                    except:
                        pass
        else:
            for i in range(X_new.shape[1]):
                feature_name = f'feature_{i}'
                if feature_name in self.baseline_distribution:
                    try:
                        baseline_stats = self.baseline_distribution[feature_name]
                        current_stats = current_distribution.get(feature_name, {})
                        
                        mean_shift = abs(current_stats.get('mean', 0) - baseline_stats.get('mean', 0))
                        
                        if baseline_stats.get('std', 0) > 0:
                            normalized_shift = mean_shift / baseline_stats['std']
                        else:
                            normalized_shift = 0
                        
                        drift_report['features'][feature_name] = {
                            'mean_shift': mean_shift,
                            'normalized_shift': normalized_shift,
                            'baseline_mean': baseline_stats.get('mean'),
                            'current_mean': current_stats.get('mean')
                        }
                        
                        if normalized_shift > self.drift_threshold:
                            drift_report['drift_detected'] = True
                    except:
                        pass
        
        if drift_report['features']:
            max_shift = max([f.get('normalized_shift', 0) for f in drift_report['features'].values()])
            drift_report['max_shift'] = max_shift
            
            if max_shift > 0.3:
                drift_report['severity'] = 'high'
            elif max_shift > 0.15:
                drift_report['severity'] = 'medium'
            else:
                drift_report['severity'] = 'low'
        
        return drift_report
    
    def check_performance_drift(self, current_metrics):
        """
        检查性能漂移
        
        参数:
            current_metrics: 当前性能指标字典
        
        返回:
            performance_report: 性能漂移报告
        """
        if self.baseline_metrics is None:
            return {
                'performance_drift': False,
                'reason': 'No baseline metrics set'
            }
        
        self.performance_history.append(current_metrics)
        
        performance_report = {
            'performance_drift': False,
            'metrics_comparison': {},
            'trend': 'stable',
            'consecutive_declines': self.consecutive_declines
        }
        
        for metric_name, baseline_value in self.baseline_metrics.items():
            if metric_name in current_metrics and baseline_value is not None:
                current_value = current_metrics[metric_name]
                if current_value is not None:
                    absolute_change = current_value - baseline_value
                    relative_change = absolute_change / (abs(baseline_value) + 1e-8)
                    
                    performance_report['metrics_comparison'][metric_name] = {
                        'baseline': baseline_value,
                        'current': current_value,
                        'absolute_change': absolute_change,
                        'relative_change': relative_change
                    }
                    
                    if relative_change < -self.performance_threshold:
                        performance_report['performance_drift'] = True
        
        if performance_report['performance_drift']:
            self.consecutive_declines += 1
        else:
            self.consecutive_declines = 0
        
        performance_report['consecutive_declines'] = self.consecutive_declines
        
        if self.consecutive_declines >= self.consecutive_decline_threshold:
            performance_report['trend'] = 'declining'
            performance_report['retrain_recommended'] = True
        elif performance_report['performance_drift']:
            performance_report['trend'] = 'warning'
        else:
            performance_report['trend'] = 'stable'
        
        return performance_report
    
    def check_retrain_needed(self, current_metrics, X_new=None, y_true=None, y_pred=None):
        """
        检查是否需要重训
        
        综合判断：
        1. 性能持续下降
        2. 数据分布显著漂移
        3. 预测置信度下降
        
        返回:
            retrain_decision: 重训决策报告
        """
        retrain_decision = {
            'retrain_needed': False,
            'reasons': [],
            'performance_report': None,
            'data_drift_report': None,
            'confidence_analysis': None
        }
        
        performance_report = self.check_performance_drift(current_metrics)
        retrain_decision['performance_report'] = performance_report
        
        if performance_report.get('retrain_recommended', False):
            retrain_decision['retrain_needed'] = True
            retrain_decision['reasons'].append(
                f"性能持续下降 {self.consecutive_declines} 个周期，超过阈值 {self.consecutive_decline_threshold}"
            )
        
        if X_new is not None:
            data_drift_report = self.check_data_drift(X_new)
            retrain_decision['data_drift_report'] = data_drift_report
            
            if data_drift_report.get('drift_detected', False):
                if data_drift_report.get('severity') == 'high':
                    retrain_decision['retrain_needed'] = True
                    retrain_decision['reasons'].append(
                        f"数据分布严重漂移 (max_shift: {data_drift_report.get('max_shift', 0):.4f})"
                    )
        
        if y_true is not None and y_pred is not None:
            if hasattr(y_pred, '__len__') and len(np.array(y_pred).shape) > 1:
                try:
                    if len(y_pred.shape) == 2:
                        confidence = np.max(y_pred, axis=1)
                        avg_confidence = np.mean(confidence)
                        
                        confidence_analysis = {
                            'average_confidence': avg_confidence,
                            'low_confidence_ratio': np.mean(confidence < 0.6)
                        }
                        
                        retrain_decision['confidence_analysis'] = confidence_analysis
                        
                        if confidence_analysis['low_confidence_ratio'] > 0.3:
                            retrain_decision['reasons'].append(
                                f"低置信度预测比例过高: {confidence_analysis['low_confidence_ratio']:.2%}"
                            )
                except:
                    pass
        
        if retrain_decision['retrain_needed']:
            self.retrain_triggered = True
            self.retrain_count += 1
            retrain_decision['retrain_count'] = self.retrain_count
        
        return retrain_decision
    
    def record_prediction(self, y_true, y_pred, y_prob=None, metadata=None):
        """
        记录预测结果（用于后续分析）
        """
        record = {
            'y_true': y_true,
            'y_pred': y_pred,
            'y_prob': y_prob,
            'timestamp': pd.Timestamp.now(),
            'metadata': metadata or {}
        }
        
        if y_true is not None and y_pred is not None:
            record['accuracy'] = accuracy_score([y_true] if np.isscalar(y_true) else y_true,
                                                 [y_pred] if np.isscalar(y_pred) else y_pred)
        
        self.prediction_history.append(record)
        
        return record
    
    def get_monitoring_summary(self):
        """
        获取监控摘要
        """
        summary = {
            'baseline_metrics': self.baseline_metrics,
            'performance_history_length': len(self.performance_history),
            'prediction_history_length': len(self.prediction_history),
            'consecutive_declines': self.consecutive_declines,
            'retrain_triggered': self.retrain_triggered,
            'retrain_count': self.retrain_count,
            'monitoring_active': self.baseline_metrics is not None
        }
        
        if len(self.performance_history) > 0:
            recent_performance = list(self.performance_history)[-5:]
            summary['recent_performance'] = recent_performance
        
        return summary
    
    def reset(self):
        """
        重置监控器（重训后调用）
        """
        self.performance_history.clear()
        self.prediction_history.clear()
        self.consecutive_declines = 0
        self.retrain_triggered = False
        
        return {
            'reset': True,
            'retrain_count': self.retrain_count
        }
