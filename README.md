# 🍎 水果蔬菜检测系统

基于 **YOLOv8n** 的轻量化水果蔬菜目标检测与计数系统，支持 Web 可视化界面，适配普通 CPU 环境。

---

## ✨ 功能特性

| 功能 | 说明 |
|------|------|
| 🎯 目标检测 | 支持 12 种水果蔬菜的实时检测 |
| 🔢 自动计数 | 同时统计每种目标的数量 |
| 🖥️ Web 界面 | 基于 Streamlit 的友好可视化界面 |
| 🏋️ 模型训练 | 支持自定义数据集训练与调参 |
| ✅ 模型验证 | mAP、精确率、召回率等指标评估 |
| 💡 轻量化 | YOLOv8n 仅 3.2M 参数，CPU 可流畅运行 |

---

## 🗂️ 项目结构

```
yolov8_project/
├── main.py               # 启动入口
├── app.py                # Streamlit Web 应用（主界面）
├── train.py              # 模型训练模块
├── detect.py             # 目标检测模块
├── utils.py              # 工具函数
├── config.py             # 全局配置
├── requirements.txt      # 依赖列表
│
├── dataset/              # 数据集目录
│   ├── data.yaml         # 数据集配置文件
│   ├── images/
│   │   ├── train/        # 训练集图片
│   │   └── val/          # 验证集图片
│   └── labels/
│       ├── train/        # 训练集标注（YOLO格式）
│       └── val/          # 验证集标注（YOLO格式）
│
├── runs/                 # 训练/检测输出结果
├── prepare_samples.py    # 样本准备工具（自动下载+标注）
└── download_samples.py   # COCO 数据集下载工具
```

---

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

> 💡 **CPU 环境**：安装 PyTorch CPU 版本即可，无需 GPU
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
> ```

### 2. 准备数据集

**方式一：使用内置示例数据（已就绪，可直接训练）**

项目已内置 156 张示例图片（120 训练 + 36 验证），涵盖 12 个类别，可直接用于流程验证。

**方式二：使用真实数据集**

将图片放入对应目录，标注文件使用 YOLO 格式（`.txt`）：

```
dataset/images/train/  ← 训练图片
dataset/images/val/    ← 验证图片
dataset/labels/train/  ← 训练标注
dataset/labels/val/    ← 验证标注
```

标注格式（每行一个目标）：
```
<class_id> <cx> <cy> <width> <height>
# 所有值均为 0~1 的归一化坐标
```

**方式三：自动下载样本**

```bash
python prepare_samples.py
```

### 3. 启动系统

```bash
python main.py
```

浏览器自动打开 `http://localhost:8501`

---

## 📋 支持的类别

| ID | 英文 | 中文 | ID | 英文 | 中文 |
|----|------|------|----|------|------|
| 0  | apple | 苹果 | 6  | grape | 葡萄 |
| 1  | banana | 香蕉 | 7  | watermelon | 西瓜 |
| 2  | orange | 橙子 | 8  | strawberry | 草莓 |
| 3  | tomato | 番茄 | 9  | pear | 梨 |
| 4  | carrot | 胡萝卜 | 10 | broccoli | 西兰花 |
| 5  | cucumber | 黄瓜 | 11 | pepper | 辣椒 |

---

## 🖥️ 界面说明

系统包含 5 个功能页面：

```
🏠 首页        — 系统概览、数据集统计
🏋️ 模型训练    — 配置训练参数、启动训练、实时查看损失曲线
✅ 模型验证    — 评估 mAP、精确率、召回率等指标
🔍 目标检测    — 上传图片/视频进行检测，显示检测框和计数
📊 结果分析    — 历史检测记录、统计图表
```

---

## ⚙️ 训练参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| epochs | 50 | 训练轮数（示例数据建议 10~20） |
| batch | 8 | 批次大小（CPU 建议 4~8） |
| imgsz | 640 | 输入图片尺寸 |
| lr0 | 0.01 | 初始学习率 |
| patience | 20 | 早停轮数 |

---

## 📊 性能指标（目标）

| 指标 | 目标值 |
|------|--------|
| mAP@0.5 | ≥ 85% |
| 精确率 | ≥ 85% |
| 召回率 | ≥ 85% |
| 误检率 | ≤ 15% |
| 漏检率 | ≤ 15% |

> 使用真实数据集（≥1000张）训练后可达到以上指标。

---

## 🔧 技术栈

- **检测算法**：YOLOv8n（Ultralytics）
- **深度学习**：PyTorch（CPU）
- **Web 框架**：Streamlit
- **图像处理**：OpenCV、Pillow
- **数据可视化**：Plotly、Matplotlib

---

## 📝 数据集建议

为达到 85%+ 的检测准确率，建议：

1. **数量**：每类至少 100 张，总计 ≥ 1200 张
2. **多样性**：不同背景、光照、角度、遮挡情况
3. **标注工具**：推荐使用 [LabelImg](https://github.com/HumanSignal/labelImg) 或 [Roboflow](https://roboflow.com)
4. **公开数据集**：
   - [Roboflow Fruits Dataset](https://universe.roboflow.com/search?q=fruits)
   - [Kaggle Fruit Recognition](https://www.kaggle.com/datasets/moltean/fruits)
   - COCO 数据集（含 apple/banana/orange/broccoli/carrot）

---

## 🐛 常见问题

**Q: 训练时提示内存不足？**
> 减小 `batch` 参数（改为 4 或 2），或降低 `imgsz`（改为 416）

**Q: 检测速度慢？**
> YOLOv8n 在 CPU 上单张图片约 200~500ms，属正常范围

**Q: 如何替换为真实数据集？**
> 将图片和 YOLO 格式标注放入 `dataset/images/` 和 `dataset/labels/` 对应目录，修改 `dataset/data.yaml` 中的 `nc` 和 `names` 即可

---

## 📄 许可证

本项目仅供学习和研究使用。
