
# ============================================================
# Streamlit Web 应用 - 水果蔬菜检测系统主界面
# ============================================================

import os
import time
import threading
import numpy as np
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
from PIL import Image

from config import (
    DATASET_DIR, DATA_YAML, RUNS_DIR, DEFAULT_CLASSES,
    CLASS_CN_MAP, MODEL_NAME
)
from utils import (
    check_dataset_structure, find_best_weights,
    get_model_info, parse_training_results, get_class_names
)
from train import run_training, run_validation, TrainingCallback
from detect import Detector, run_test_on_folder

# ------------------------------------------------------------------ #
#  页面基础配置
# ------------------------------------------------------------------ #
st.set_page_config(
    page_title="🍎 水果蔬菜检测系统",
    page_icon="🥦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------ #
#  全局 CSS 样式
# ------------------------------------------------------------------ #
st.markdown("""
<style>
/* 主标题 */
.main-title {
    font-size: 2.2rem;
    font-weight: 700;
    color: #2E7D32;
    text-align: center;
    padding: 0.5rem 0 0.2rem 0;
}
.sub-title {
    font-size: 1rem;
    color: #666;
    text-align: center;
    margin-bottom: 1.5rem;
}
/* 指标卡片 */
.metric-card {
    background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    border-radius: 12px;
    padding: 1rem 1.2rem;
    text-align: center;
    box-shadow: 0 2px 8px rgba(0,0,0,0.08);
}
.metric-value {
    font-size: 1.8rem;
    font-weight: 700;
    color: #1565C0;
}
.metric-label {
    font-size: 0.85rem;
    color: #555;
    margin-top: 0.2rem;
}
/* 状态徽章 */
.badge-green {
    background: #E8F5E9;
    color: #2E7D32;
    border-radius: 20px;
    padding: 2px 12px;
    font-size: 0.85rem;
    font-weight: 600;
}
.badge-red {
    background: #FFEBEE;
    color: #C62828;
    border-radius: 20px;
    padding: 2px 12px;
    font-size: 0.85rem;
    font-weight: 600;
}
/* 检测结果表格 */
.count-table {
    width: 100%;
    border-collapse: collapse;
}
.count-table th {
    background: #E8F5E9;
    color: #2E7D32;
    padding: 8px 12px;
    text-align: left;
    font-size: 0.9rem;
}
.count-table td {
    padding: 6px 12px;
    border-bottom: 1px solid #f0f0f0;
    font-size: 0.9rem;
}
.count-table tr:hover td {
    background: #f9f9f9;
}
/* 进度条容器 */
.log-box {
    background: #1e1e1e;
    color: #d4d4d4;
    font-family: 'Courier New', monospace;
    font-size: 0.82rem;
    padding: 12px;
    border-radius: 8px;
    height: 280px;
    overflow-y: auto;
    line-height: 1.6;
}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ #
#  Session State 初始化
# ------------------------------------------------------------------ #
def init_session():
    defaults = {
        "detector": None,
        "detector_loaded": False,
        "detector_weights": "",
        "train_callback": None,
        "train_thread": None,
        "train_running": False,
        "train_logs": [],
        "train_metrics_history": {},
        "val_result": None,
        "test_result": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_session()


# ------------------------------------------------------------------ #
#  侧边栏
# ------------------------------------------------------------------ #
def render_sidebar():
    with st.sidebar:
        st.markdown("## 🥦 系统导航")
        st.markdown("---")

        page = st.radio(
            "选择功能模块",
            ["🏠 系统概览", "🎓 模型训练", "✅ 模型验证", "🔍 目标检测", "🧪 批量测试"],
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.markdown("### ⚙️ 模型状态")

        best_pt = find_best_weights(RUNS_DIR)
        if best_pt:
            info = get_model_info(best_pt)
            st.success(f"✅ 已有训练权重")
            st.caption(f"📁 {Path(best_pt).name}")
            st.caption(f"💾 {info['size_mb']} MB")
            st.caption(f"🕐 {info['modified']}")
        else:
            st.warning("⚠️ 暂无训练权重")
            st.caption(f"将使用预训练 {MODEL_NAME}")

        st.markdown("---")
        st.markdown("### 📂 数据集状态")
        check = check_dataset_structure(DATASET_DIR)
        if check["valid"]:
            st.success(f"✅ 数据集就绪")
            st.caption(f"训练集：{check['train_images']} 张")
            st.caption(f"验证集：{check['val_images']} 张")
            if check["classes"]:
                st.caption(f"类别数：{len(check['classes'])}")
        else:
            st.error("❌ 数据集未就绪")
            st.caption(check["message"])

        st.markdown("---")
        st.caption("基于 YOLOv8n | CPU 推理")
        st.caption("水果蔬菜检测系统 v1.0")

    return page.split(" ", 1)[1]  # 去掉 emoji 前缀


# ------------------------------------------------------------------ #
#  页面：系统概览
# ------------------------------------------------------------------ #
def page_overview():
    st.markdown('<div class="main-title">🍎 水果蔬菜智能检测系统</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">基于 YOLOv8n 轻量化模型 | 支持多种水果蔬菜检测与计数</div>',
                unsafe_allow_html=True)

    st.markdown("---")

    # 系统指标卡片
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">YOLOv8n</div>
            <div class="metric-label">检测模型</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        check = check_dataset_structure(DATASET_DIR)
        total = check["train_images"] + check["val_images"]
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{total if total > 0 else "--"}</div>
            <div class="metric-label">数据集图像数</div>
        </div>""", unsafe_allow_html=True)
    with col3:
        nc = len(check.get("classes", DEFAULT_CLASSES))
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{nc}</div>
            <div class="metric-label">检测类别数</div>
        </div>""", unsafe_allow_html=True)
    with col4:
        best_pt = find_best_weights(RUNS_DIR)
        status = "就绪" if best_pt else "待训练"
        color = "#2E7D32" if best_pt else "#E65100"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="color:{color}">{status}</div>
            <div class="metric-label">模型状态</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # 系统功能介绍
    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("### 🚀 系统功能")
        st.markdown("""
        | 模块 | 功能描述 |
        |------|---------|
        | 🎓 模型训练 | 基于已有数据集训练 YOLOv8n 模型 |
        | ✅ 模型验证 | 评估模型精度（mAP、Precision、Recall）|
        | 🔍 目标检测 | 上传图片，实时检测并计数 |
        | 🧪 批量测试 | 对测试集批量推理，统计结果 |
        """)

    with col_r:
        st.markdown("### 🎯 支持检测类别")
        yaml_classes = check.get("classes", DEFAULT_CLASSES)
        if yaml_classes:
            cols = st.columns(3)
            for i, cls in enumerate(yaml_classes):
                cn = CLASS_CN_MAP.get(cls, cls)
                cols[i % 3].markdown(f"- **{cn}** `{cls}`")
        else:
            st.info("请先配置数据集以查看类别信息")

    st.markdown("---")
    st.markdown("### 📋 快速开始")
    st.markdown("""
    1. **准备数据集** → 将数据集放入 `dataset/` 目录，确保包含 `images/`、`labels/`、`data.yaml`
    2. **训练模型** → 进入「模型训练」模块，配置参数后开始训练
    3. **验证效果** → 进入「模型验证」模块，查看 mAP 等指标
    4. **开始检测** → 进入「目标检测」模块，上传图片即可检测
    """)


# ------------------------------------------------------------------ #
#  页面：模型训练
# ------------------------------------------------------------------ #
def page_training():
    st.markdown("## 🎓 模型训练")
    st.markdown("配置训练参数，基于您的数据集训练 YOLOv8n 模型。")

    # 数据集检查
    check = check_dataset_structure(DATASET_DIR)
    if not check["valid"]:
        st.error(f"❌ 数据集未就绪：{check['message']}")
        st.info(f"请将数据集放入：`{DATASET_DIR}`")
        st.markdown("""
        **数据集目录结构要求：**
        ```
        dataset/
        ├── images/
        │   ├── train/   ← 训练图像
        │   └── val/     ← 验证图像
        ├── labels/
        │   ├── train/   ← YOLO格式标注
        │   └── val/
        └── data.yaml    ← 数据集配置
        ```
        """)
        return

    st.success(f"✅ 数据集就绪 | {check['message']}")

    # 类别配置
    yaml_classes = check.get("classes", [])
    if not yaml_classes:
        st.warning("⚠️ data.yaml 中未找到类别信息，将使用默认类别")
        yaml_classes = DEFAULT_CLASSES

    with st.expander("📋 当前数据集类别", expanded=False):
        cols = st.columns(4)
        for i, cls in enumerate(yaml_classes):
            cn = CLASS_CN_MAP.get(cls, cls)
            cols[i % 4].markdown(f"`{cls}` {cn}")

    st.markdown("---")
    st.markdown("### ⚙️ 训练参数配置")

    col1, col2, col3 = st.columns(3)
    with col1:
        epochs = st.slider("训练轮数 (Epochs)", 10, 300, 100, 10,
                           help="建议 CPU 环境下设置 50-100 轮")
        batch = st.select_slider("批次大小 (Batch)", [4, 8, 16], value=8,
                                  help="CPU 环境建议 4-8")
    with col2:
        imgsz = st.select_slider("输入尺寸 (imgsz)", [320, 416, 512, 640], value=640,
                                  help="较小尺寸可加快 CPU 训练速度")
        lr0 = st.select_slider("初始学习率", [0.001, 0.005, 0.01, 0.02], value=0.01)
    with col3:
        patience = st.slider("早停轮数 (Patience)", 5, 50, 20,
                              help="验证集指标连续 N 轮不提升则停止")
        train_ratio = st.slider("训练集比例", 0.7, 0.9, 0.8, 0.05,
                                 help="仅在简单结构数据集时生效")

    st.markdown("---")

    # 训练控制
    col_btn1, col_btn2, col_btn3, _ = st.columns([1, 1, 1, 2])

    with col_btn1:
        start_btn = st.button("🚀 开始训练", type="primary",
                               disabled=st.session_state.train_running)
    with col_btn2:
        stop_btn = st.button("⏹ 停止训练", type="secondary",
                              disabled=not st.session_state.train_running)
    with col_btn3:
        refresh_btn = st.button("🔄 刷新状态")

    # 停止训练
    if stop_btn and st.session_state.train_running:
        cb = st.session_state.train_callback
        if cb is not None:
            cb.request_stop()
            st.warning("⏳ 已发送停止信号，等待当前 Epoch 结束后停止...")

    # 启动训练
    if start_btn and not st.session_state.train_running:
        callback = TrainingCallback()
        st.session_state.train_callback = callback
        st.session_state.train_running = True
        st.session_state.train_logs = []

        def train_worker():
            run_training(
                dataset_dir=DATASET_DIR,
                class_names=yaml_classes,
                epochs=epochs,
                batch=batch,
                imgsz=imgsz,
                lr0=lr0,
                patience=patience,
                callback=callback,
            )
            st.session_state.train_running = False

        thread = threading.Thread(target=train_worker, daemon=True)
        st.session_state.train_thread = thread
        thread.start()
        st.rerun()

    # 显示训练进度
    if st.session_state.train_callback is not None:
        cb: TrainingCallback = st.session_state.train_callback

        # 进度条
        progress = cb.progress
        epoch_now = cb.current_epoch
        epoch_total = cb.total_epochs

        if epoch_total > 0:
            st.progress(progress, text=f"训练进度：{epoch_now}/{epoch_total} Epoch")
        else:
            st.progress(0.0, text="准备中...")

        # 实时指标
        metrics = cb.metrics
        if metrics:
            m_col1, m_col2, m_col3, m_col4 = st.columns(4)
            m_col1.metric("mAP50", f"{metrics.get('metrics/mAP50(B)', 0):.4f}")
            m_col2.metric("Precision", f"{metrics.get('metrics/precision(B)', 0):.4f}")
            m_col3.metric("Recall", f"{metrics.get('metrics/recall(B)', 0):.4f}")
            m_col4.metric("mAP50-95", f"{metrics.get('metrics/mAP50-95(B)', 0):.4f}")

        # 日志输出
        logs = cb.logs
        if logs:
            log_text = "\n".join(logs[-30:])  # 最近30条
            st.markdown("**训练日志：**")
            st.code(log_text, language=None)

        # 完成状态
        if cb.finished:
            if cb.error:
                st.error(f"❌ 训练失败：{cb.error}")
            elif cb.stop_requested:
                st.warning("⏹ 训练已被手动停止。如有保存权重，可前往「模型验证」查看效果。")
            else:
                st.success("🎉 训练完成！请前往「模型验证」查看效果。")
                # 显示训练曲线
                results_csv = Path(RUNS_DIR) / "train" / "results.csv"
                if results_csv.exists():
                    _render_training_curves(str(results_csv))
        elif st.session_state.train_running:
            # 自动刷新
            time.sleep(2)
            st.rerun()

    # 手动刷新
    if refresh_btn:
        st.rerun()

    # 历史训练结果
    results_csv = Path(RUNS_DIR) / "train" / "results.csv"
    if results_csv.exists() and not st.session_state.train_running:
        st.markdown("---")
        st.markdown("### 📈 历史训练曲线")
        _render_training_curves(str(results_csv))


def _render_training_curves(results_csv: str):
    """渲染训练曲线图表。"""
    metrics = parse_training_results(results_csv)
    if not metrics["epoch"]:
        return

    tab1, tab2 = st.tabs(["损失曲线", "精度曲线"])

    with tab1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=metrics["epoch"], y=metrics["train_loss"],
            mode="lines", name="训练损失",
            line=dict(color="#1565C0", width=2)
        ))
        fig.add_trace(go.Scatter(
            x=metrics["epoch"], y=metrics["val_loss"],
            mode="lines", name="验证损失",
            line=dict(color="#E53935", width=2)
        ))
        fig.update_layout(
            title="训练/验证损失曲线",
            xaxis_title="Epoch",
            yaxis_title="Loss",
            height=350,
            margin=dict(l=40, r=20, t=40, b=40),
            legend=dict(x=0.7, y=0.95),
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=metrics["epoch"], y=metrics["mAP50"],
            mode="lines", name="mAP@0.5",
            line=dict(color="#2E7D32", width=2)
        ))
        fig2.add_trace(go.Scatter(
            x=metrics["epoch"], y=metrics["precision"],
            mode="lines", name="Precision",
            line=dict(color="#F57F17", width=2)
        ))
        fig2.add_trace(go.Scatter(
            x=metrics["epoch"], y=metrics["recall"],
            mode="lines", name="Recall",
            line=dict(color="#6A1B9A", width=2)
        ))
        # 添加 85% 目标线
        fig2.add_hline(y=0.85, line_dash="dash", line_color="red",
                       annotation_text="目标 85%")
        fig2.update_layout(
            title="精度指标曲线",
            xaxis_title="Epoch",
            yaxis_title="Score",
            yaxis=dict(range=[0, 1.05]),
            height=350,
            margin=dict(l=40, r=20, t=40, b=40),
            legend=dict(x=0.02, y=0.05),
        )
        st.plotly_chart(fig2, use_container_width=True)


# ------------------------------------------------------------------ #
#  页面：模型验证
# ------------------------------------------------------------------ #
def page_validation():
    st.markdown("## ✅ 模型验证")
    st.markdown("对训练好的模型进行验证，评估检测精度。")

    # 权重选择
    best_pt = find_best_weights(RUNS_DIR)
    weights_options = []
    if best_pt:
        weights_options.append(best_pt)
    weights_options.append(MODEL_NAME)  # 预训练模型作为备选

    weights_path = st.selectbox(
        "选择模型权重",
        weights_options,
        format_func=lambda x: f"{'✅ 训练权重' if 'best.pt' in x else '📦 预训练'} | {Path(x).name}",
    )

    col1, col2 = st.columns([1, 3])
    with col1:
        val_btn = st.button("▶️ 开始验证", type="primary")

    if val_btn:
        if not os.path.exists(str(Path(DATASET_DIR) / "data.yaml")):
            st.error("❌ 未找到 data.yaml，请先准备数据集")
            return

        with st.spinner("验证中，请稍候..."):
            result = run_validation(weights_path, DATASET_DIR)

        st.session_state.val_result = result

    # 显示验证结果
    if st.session_state.val_result:
        result = st.session_state.val_result
        if result["success"]:
            st.success(f"✅ {result['message']}")
            metrics = result["metrics"]

            # 指标卡片
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("mAP@0.5", f"{metrics['mAP50']:.4f}",
                      delta="达标 ✓" if metrics['mAP50'] >= 0.85 else "未达标")
            c2.metric("mAP@0.5:0.95", f"{metrics['mAP50-95']:.4f}")
            c3.metric("Precision", f"{metrics['Precision']:.4f}",
                      delta="达标 ✓" if metrics['Precision'] >= 0.85 else "未达标")
            c4.metric("Recall", f"{metrics['Recall']:.4f}",
                      delta="达标 ✓" if metrics['Recall'] >= 0.85 else "未达标")

            # 雷达图
            st.markdown("---")
            _render_metrics_radar(metrics)

            # 达标判断
            st.markdown("---")
            st.markdown("### 📋 技术指标评估")
            map50_ok = metrics['mAP50'] >= 0.85
            prec_ok = metrics['Precision'] >= 0.85
            rec_ok = metrics['Recall'] >= 0.85

            rows = [
                ("检测准确率 (mAP50)", f"{metrics['mAP50']*100:.1f}%", "≥ 85%", map50_ok),
                ("精确率 (Precision)", f"{metrics['Precision']*100:.1f}%", "≥ 85%", prec_ok),
                ("召回率 (Recall)", f"{metrics['Recall']*100:.1f}%", "≥ 85%", rec_ok),
                ("误检率 (1-Precision)", f"{(1-metrics['Precision'])*100:.1f}%", "≤ 15%", prec_ok),
                ("漏检率 (1-Recall)", f"{(1-metrics['Recall'])*100:.1f}%", "≤ 15%", rec_ok),
            ]
            table_html = """
            <table class="count-table">
            <tr><th>指标</th><th>当前值</th><th>目标</th><th>状态</th></tr>
            """
            for name, val, target, ok in rows:
                badge = '<span class="badge-green">✓ 达标</span>' if ok else '<span class="badge-red">✗ 未达标</span>'
                table_html += f"<tr><td>{name}</td><td><b>{val}</b></td><td>{target}</td><td>{badge}</td></tr>"
            table_html += "</table>"
            st.markdown(table_html, unsafe_allow_html=True)

        else:
            st.error(f"❌ {result['message']}")


def _render_metrics_radar(metrics: dict):
    """渲染精度雷达图。"""
    categories = ["mAP50", "mAP50-95", "Precision", "Recall"]
    values = [
        metrics["mAP50"],
        metrics["mAP50-95"],
        metrics["Precision"],
        metrics["Recall"],
    ]
    values_pct = [v * 100 for v in values]

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=values_pct + [values_pct[0]],
        theta=categories + [categories[0]],
        fill="toself",
        name="当前模型",
        line_color="#2E7D32",
        fillcolor="rgba(46,125,50,0.2)",
    ))
    # 目标线
    fig.add_trace(go.Scatterpolar(
        r=[85, 85, 85, 85, 85],
        theta=categories + [categories[0]],
        mode="lines",
        name="目标 85%",
        line=dict(color="red", dash="dash", width=1.5),
    ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        showlegend=True,
        title="模型精度雷达图",
        height=380,
        margin=dict(l=60, r=60, t=60, b=40),
    )
    st.plotly_chart(fig, use_container_width=True)


# ------------------------------------------------------------------ #
#  页面：目标检测
# ------------------------------------------------------------------ #
def page_detection():
    st.markdown("## 🔍 目标检测")
    st.markdown("上传图片，实时检测水果蔬菜并统计数量。")

    # 模型加载区
    with st.sidebar:
        st.markdown("---")
        st.markdown("### 🔧 检测设置")
        best_pt = find_best_weights(RUNS_DIR)
        weight_choice = st.selectbox(
            "模型权重",
            [best_pt, MODEL_NAME] if best_pt else [MODEL_NAME],
            format_func=lambda x: Path(x).name if x else "无",
            key="det_weight_select",
        )
        conf_thresh = st.slider("置信度阈值", 0.1, 0.9, 0.25, 0.05, key="conf_slider")
        iou_thresh = st.slider("NMS IoU 阈值", 0.1, 0.9, 0.45, 0.05, key="iou_slider")

        load_btn = st.button("🔄 加载/切换模型", key="load_model_btn")

    # 加载模型
    if load_btn or (not st.session_state.detector_loaded):
        if weight_choice:
            data_yaml = str(Path(DATASET_DIR) / "data.yaml")
            detector = Detector(weight_choice, data_yaml)
            with st.spinner("加载模型中..."):
                ok, msg = detector.load()
            if ok:
                st.session_state.detector = detector
                st.session_state.detector_loaded = True
                st.session_state.detector_weights = weight_choice
                st.sidebar.success(f"✅ {msg}")
            else:
                st.sidebar.error(f"❌ {msg}")

    # 图片上传与检测
    if not st.session_state.detector_loaded:
        st.info("👈 请先在左侧加载模型")
        return

    detector: Detector = st.session_state.detector

    uploaded = st.file_uploader(
        "上传图片（支持 JPG、PNG、JPEG）",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=False,
    )

    if uploaded is not None:
        pil_img = Image.open(uploaded)

        col_orig, col_result = st.columns(2)
        with col_orig:
            st.markdown("**原始图像**")
            st.image(pil_img, use_container_width=True)

        with st.spinner("检测中..."):
            annotated_rgb, detections, counts = detector.detect_pil(
                pil_img, conf=conf_thresh, iou=iou_thresh
            )

        with col_result:
            st.markdown("**检测结果**")
            st.image(annotated_rgb, use_container_width=True)

        st.markdown("---")

        # 检测统计
        col_stat, col_chart = st.columns([1, 2])

        with col_stat:
            st.markdown("### 📊 检测统计")
            total = len(detections)
            st.markdown(f"**检测到目标总数：** `{total}` 个")

            if counts:
                table_html = """
                <table class="count-table">
                <tr><th>类别</th><th>数量</th></tr>
                """
                for cls_name, cnt in sorted(counts.items(), key=lambda x: -x[1]):
                    table_html += f"<tr><td>{cls_name}</td><td><b>{cnt}</b></td></tr>"
                table_html += "</table>"
                st.markdown(table_html, unsafe_allow_html=True)
            else:
                st.info("未检测到目标，可尝试降低置信度阈值")

        with col_chart:
            if counts:
                st.markdown("### 📈 类别分布")
                fig = px.bar(
                    x=list(counts.keys()),
                    y=list(counts.values()),
                    labels={"x": "类别", "y": "数量"},
                    color=list(counts.values()),
                    color_continuous_scale="Greens",
                    title="各类别检测数量",
                )
                fig.update_layout(
                    height=300,
                    margin=dict(l=20, r=20, t=40, b=40),
                    showlegend=False,
                    coloraxis_showscale=False,
                )
                st.plotly_chart(fig, use_container_width=True)

        # 详细检测列表
        if detections:
            with st.expander(f"📋 详细检测列表（共 {len(detections)} 个）", expanded=False):
                det_data = []
                for i, det in enumerate(detections):
                    cls_id = int(det["cls"])
                    cls_name = detector.class_names[cls_id] if cls_id < len(detector.class_names) else str(cls_id)
                    cn_name = CLASS_CN_MAP.get(cls_name, cls_name)
                    x1, y1, x2, y2 = [int(v) for v in det["box"]]
                    det_data.append({
                        "序号": i + 1,
                        "类别": cn_name,
                        "置信度": f"{det['conf']:.3f}",
                        "位置 (x1,y1,x2,y2)": f"({x1},{y1},{x2},{y2})",
                    })
                import pandas as pd
                st.dataframe(pd.DataFrame(det_data), use_container_width=True, hide_index=True)


# ------------------------------------------------------------------ #
#  页面：批量测试
# ------------------------------------------------------------------ #
def page_batch_test():
    st.markdown("## 🧪 批量测试")
    st.markdown("对测试集图像进行批量推理，统计整体检测结果。")

    col1, col2 = st.columns(2)
    with col1:
        best_pt = find_best_weights(RUNS_DIR)
        weights_path = st.selectbox(
            "模型权重",
            [best_pt, MODEL_NAME] if best_pt else [MODEL_NAME],
            format_func=lambda x: Path(x).name if x else "无",
            key="test_weight",
        )
        test_dir = st.text_input(
            "测试图像目录",
            value=str(Path(DATASET_DIR) / "images" / "val"),
            help="输入包含测试图像的目录路径",
        )
    with col2:
        conf = st.slider("置信度阈值", 0.1, 0.9, 0.25, 0.05, key="test_conf")
        iou = st.slider("NMS IoU 阈值", 0.1, 0.9, 0.45, 0.05, key="test_iou")
        save_results = st.checkbox("保存标注结果图像", value=True)

    st.markdown("---")
    test_btn = st.button("🚀 开始批量测试", type="primary")

    if test_btn:
        data_yaml = str(Path(DATASET_DIR) / "data.yaml")
        with st.spinner("批量检测中，请稍候..."):
            result = run_test_on_folder(
                weights_path=weights_path,
                test_dir=test_dir,
                data_yaml=data_yaml,
                conf=conf,
                iou=iou,
                save_results=save_results,
            )
        st.session_state.test_result = result

    # 显示测试结果
    if st.session_state.test_result:
        result = st.session_state.test_result
        if result["success"]:
            st.success(f"✅ {result['message']}")

            # 汇总指标
            c1, c2, c3 = st.columns(3)
            c1.metric("测试图像数", result["total_images"])
            c2.metric("检测目标总数", result["total_detections"])
            avg = result["total_detections"] / max(result["total_images"], 1)
            c3.metric("平均每图目标数", f"{avg:.1f}")

            # 各类别统计
            if result["per_class_counts"]:
                st.markdown("---")
                st.markdown("### 📊 各类别检测统计")

                col_tbl, col_pie = st.columns(2)
                with col_tbl:
                    import pandas as pd
                    df = pd.DataFrame(
                        list(result["per_class_counts"].items()),
                        columns=["类别", "检测数量"]
                    ).sort_values("检测数量", ascending=False)
                    df["占比"] = (df["检测数量"] / df["检测数量"].sum() * 100).map("{:.1f}%".format)
                    st.dataframe(df, use_container_width=True, hide_index=True)

                with col_pie:
                    fig = px.pie(
                        values=list(result["per_class_counts"].values()),
                        names=list(result["per_class_counts"].keys()),
                        title="各类别检测占比",
                        color_discrete_sequence=px.colors.qualitative.Set3,
                    )
                    fig.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20))
                    st.plotly_chart(fig, use_container_width=True)

            if save_results and result["output_dir"]:
                st.info(f"📁 标注结果已保存至：`{result['output_dir']}`")
        else:
            st.error(f"❌ {result['message']}")


# ------------------------------------------------------------------ #
#  主入口
# ------------------------------------------------------------------ #
def main():
    page = render_sidebar()

    if page == "系统概览":
        page_overview()
    elif page == "模型训练":
        page_training()
    elif page == "模型验证":
        page_validation()
    elif page == "目标检测":
        page_detection()
    elif page == "批量测试":
        page_batch_test()


if __name__ == "__main__":
    main()
