# ============================================================
# 水果蔬菜检测系统 - 主入口
# 运行方式：python main.py
# ============================================================

import os
import sys
import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).parent


def check_dependencies():
    """检查关键依赖是否已安装。"""
    required = ["ultralytics", "streamlit", "cv2", "plotly"]
    missing = []
    for pkg in required:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    return missing


def init_directories():
    """初始化必要的目录结构。"""
    dirs = [
        BASE_DIR / "dataset" / "images" / "train",
        BASE_DIR / "dataset" / "images" / "val",
        BASE_DIR / "dataset" / "labels" / "train",
        BASE_DIR / "dataset" / "labels" / "val",
        BASE_DIR / "runs",
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    print("✅ 目录结构初始化完成")


def launch_web():
    """启动 Streamlit Web 应用。"""
    app_path = str(BASE_DIR / "app.py")
    print("🚀 启动 Web 界面...")
    print("📌 访问地址：http://localhost:8501")
    subprocess.run([
        sys.executable, "-m", "streamlit", "run", app_path,
        "--server.port", "8501",
        "--server.headless", "false",
        "--browser.gatherUsageStats", "false",
        "--theme.primaryColor", "#2E7D32",
        "--theme.backgroundColor", "#FFFFFF",
        "--theme.secondaryBackgroundColor", "#F0F2F6",
        "--theme.textColor", "#262730",
    ])


if __name__ == "__main__":
    print("=" * 50)
    print("  🍎 水果蔬菜智能检测系统")
    print("  基于 YOLOv8n | CPU 推理")
    print("=" * 50)

    # 检查依赖
    missing = check_dependencies()
    if missing:
        print(f"⚠️  缺少依赖：{missing}")
        print("请运行：pip install -r requirements.txt")
        sys.exit(1)

    # 初始化目录
    init_directories()

    # 启动 Web 应用
    launch_web()