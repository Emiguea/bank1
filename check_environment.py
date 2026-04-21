#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
环境检查脚本 - 验证所有依赖是否正确安装
"""

import sys
import subprocess

print("=" * 60)
print("环境检查 - 银行客户流失预测分析系统")
print("=" * 60)

required_packages = [
    ('pandas', 'pd'),
    ('numpy', 'np'),
    ('sklearn', 'sklearn'),
    ('imblearn', 'imblearn'),
    ('matplotlib', 'plt'),
    ('seaborn', 'sns')
]

all_ok = True

for package_name, import_name in required_packages:
    try:
        if import_name == 'sklearn':
            import sklearn
            version = sklearn.__version__
        elif import_name == 'imblearn':
            import imblearn
            version = imblearn.__version__
        elif import_name == 'pd':
            import pandas as pd
            version = pd.__version__
        elif import_name == 'np':
            import numpy as np
            version = np.__version__
        elif import_name == 'plt':
            import matplotlib
            version = matplotlib.__version__
        elif import_name == 'sns':
            import seaborn as sns
            version = sns.__version__
        
        print(f"[OK] {package_name} {version}")
    except ImportError as e:
        print(f"[FAIL] {package_name} 未安装: {e}")
        all_ok = False

print("\n" + "-" * 60)

if all_ok:
    print("\n所有依赖已正确安装！")
    print("\n您现在可以运行主程序:")
    print("  python src/main.py")
    print("\n或者运行完整分析（启用网格搜索，较慢但更优）:")
    print("  修改 src/main.py 中 use_grid_search=True")
else:
    print("\n部分依赖未安装，请运行以下命令安装:")
    print("\n使用 pip:")
    print("  pip install pandas numpy scikit-learn imbalanced-learn matplotlib seaborn")
    print("\n或者使用 conda:")
    print("  conda install -c conda-forge scikit-learn imbalanced-learn matplotlib seaborn pandas numpy")

print("\n" + "=" * 60)

if all_ok:
    print("\n快速测试 - 验证数据加载...")
    try:
        import pandas as pd
        import os
        
        script_dir = os.path.dirname(os.path.abspath(__file__))
        data_path = os.path.join(script_dir, 'src', 'Churn-Modelling-new.csv')
        
        if os.path.exists(data_path):
            df = pd.read_csv(data_path)
            print(f"[OK] 数据加载成功: {df.shape[0]} 行, {df.shape[1]} 列")
            print(f"[OK] 目标列 'Exited' 分布:")
            print(f"     未流失 (0): {df['Exited'].value_counts().get(0, 0)}")
            print(f"     流失 (1): {df['Exited'].value_counts().get(1, 0)}")
            print(f"     流失率: {df['Exited'].mean()*100:.2f}%")
        else:
            print(f"[警告] 未找到数据文件: {data_path}")
    except Exception as e:
        print(f"[错误] 数据加载失败: {e}")

print("\n检查完成！")
