#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
系统启动脚本
"""

import os
import sys

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def check_dependencies():
    """检查依赖"""
    try:
        import flask
        import numpy
        import pandas
        print("[OK] 基础依赖已安装")
        
        # torch是可选的
        try:
            import torch
            print("[OK] PyTorch已安装（使用GPU加速版本）")
        except ImportError:
            print("[INFO] PyTorch未安装，将使用NumPy版本（功能相同，速度稍慢）")
        
        return True
    except ImportError as e:
        print(f"[ERROR] 缺少依赖: {e}")
        print("\n请运行: pip install -r requirements_simple.txt")
        return False

def main():
    """主函数"""
    print("="*60)
    print("光储微电网能量管理系统")
    print("基于深度强化学习的智能调度")
    print("="*60)
    
    # 检查依赖
    if not check_dependencies():
        return
    
    # 导入并启动应用
    from app import app, init_system
    
    print("\n初始化系统...")
    init_system()
    
    print("\n" + "="*60)
    print("启动Web服务...")
    print("访问地址: http://localhost:5000")
    print("="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)

if __name__ == '__main__':
    main()
