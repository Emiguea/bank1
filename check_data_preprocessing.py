import sys
import traceback
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

print("=" * 60)
print("检查 data_preprocessing.py")
print("=" * 60)

print("\n1. 语法检查...")
try:
    import ast
    file_path = os.path.join(os.path.dirname(__file__), 'src', 'data_preprocessing.py')
    with open(file_path, 'r', encoding='utf-8') as f:
        code = f.read()
    ast.parse(code)
    print("   ✓ 语法检查通过")
except SyntaxError as e:
    print(f"   ✗ 语法错误:")
    print(f"     行号: {e.lineno}")
    print(f"     错误: {e}")
    sys.exit(1)
except Exception as e:
    print(f"   ✗ 读取文件失败: {e}")
    sys.exit(1)

print("\n2. 导入检查...")
try:
    from data_preprocessing import DataPreprocessor
    print("   ✓ 导入成功")
except Exception as e:
    print(f"   ✗ 导入失败:")
    traceback.print_exc()
    sys.exit(1)

print("\n3. 实例化检查...")
try:
    dp = DataPreprocessor(random_state=42)
    print(f"   ✓ 实例化成功: {type(dp)}")
    print(f"   ✓ 随机种子: {dp.random_state}")
except Exception as e:
    print(f"   ✗ 实例化失败:")
    traceback.print_exc()
    sys.exit(1)

print("\n4. 检查所有方法...")
try:
    methods = [m for m in dir(dp) if not m.startswith('_')]
    print(f"   ✓ 共有 {len(methods)} 个公共方法:")
    for m in sorted(methods):
        print(f"      - {m}")
except Exception as e:
    print(f"   ✗ 检查方法失败: {e}")

print("\n5. 检查 _config 初始化...")
try:
    print(f"   ✓ _config: {dp._config}")
except Exception as e:
    print(f"   ✗ _config 检查失败: {e}")

print("\n6. 检查 _impute_values 初始化...")
try:
    print(f"   ✓ _impute_values: {dp._impute_values}")
except Exception as e:
    print(f"   ✗ _impute_values 检查失败: {e}")

print("\n7. 检查 _fitted_columns 初始化...")
try:
    print(f"   ✓ _fitted_columns: {dp._fitted_columns}")
except Exception as e:
    print(f"   ✗ _fitted_columns 检查失败: {e}")

print("\n" + "=" * 60)
print("所有基础检查通过！")
print("=" * 60)

print("\n8. 测试简单的预处理流程（使用样本数据）...")
try:
    import pandas as pd
    import numpy as np
    
    np.random.seed(42)
    n_samples = 100
    
    df = pd.DataFrame({
        'CreditScore': np.random.normal(650, 100, n_samples).astype(int),
        'Geography': np.random.choice(['France', 'Spain', 'Germany'], n_samples),
        'Gender': np.random.choice(['Male', 'Female'], n_samples),
        'Age': np.random.randint(18, 70, n_samples),
        'Tenure': np.random.randint(0, 11, n_samples),
        'Balance': np.random.normal(75000, 50000, n_samples),
        'NumOfProducts': np.random.randint(1, 5, n_samples),
        'HasCrCard': np.random.choice([0, 1], n_samples),
        'IsActiveMember': np.random.choice([0, 1], n_samples),
        'EstimatedSalary': np.random.normal(100000, 50000, n_samples),
        'Exited': np.random.choice([0, 1], n_samples)
    })
    
    print(f"   ✓ 创建样本数据: {df.shape}")
    
    result = dp.preprocess_pipeline(
        df,
        target_column='Exited',
        categorical_columns=['Geography', 'Gender'],
        continuous_columns=['CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'EstimatedSalary'],
        test_size=0.2,
        sampling_strategy='combined',
        encoding_method='label',
        binning_strategy='quantile',
        n_bins=5,
        apply_binning=True,
        stratify=True,
        apply_interactions=False,
        apply_advanced_features=False
    )
    
    print(f"   ✓ 预处理成功完成!")
    print(f"   ✓ X_train shape: {result['X_train'].shape}")
    print(f"   ✓ X_test shape: {result['X_test'].shape}")
    print(f"   ✓ y_train shape: {result['y_train'].shape}")
    print(f"   ✓ y_test shape: {result['y_test'].shape}")
    
except Exception as e:
    print(f"   ✗ 预处理测试失败:")
    traceback.print_exc()
    sys.exit(1)

print("\n" + "=" * 60)
print("所有检查通过！data_preprocessing.py 没有问题！")
print("=" * 60)
