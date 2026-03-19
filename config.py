
# ============================================================
# 系统全局配置文件
# ============================================================

import os

# ---- 项目根目录 ----
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---- 数据集配置 ----
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
IMAGES_DIR = os.path.join(DATASET_DIR, "images")
LABELS_DIR = os.path.join(DATASET_DIR, "labels")
DATA_YAML = os.path.join(DATASET_DIR, "data.yaml")

# ---- 模型配置 ----
MODEL_NAME = "yolov8n.pt"          # 使用 YOLOv8n 轻量模型
RUNS_DIR = os.path.join(BASE_DIR, "runs")
WEIGHTS_DIR = os.path.join(RUNS_DIR, "weights")

# ---- 训练超参数 ----
TRAIN_CONFIG = {
    "epochs": 100,
    "imgsz": 640,
    "batch": 8,           # CPU 环境下适当减小 batch
    "lr0": 0.01,
    "lrf": 0.01,
    "momentum": 0.937,
    "weight_decay": 0.0005,
    "warmup_epochs": 3,
    "patience": 20,       # 早停轮数
    "device": "cpu",
    "workers": 4,
    "project": RUNS_DIR,
    "name": "train",
    "exist_ok": True,
    "pretrained": True,
    "optimizer": "SGD",
    "verbose": True,
    "val": True,
    "plots": True,
    "save": True,
    "save_period": 10,
    "cache": False,       # CPU 环境关闭缓存节省内存
    "rect": False,
    "cos_lr": True,       # 余弦学习率调度
    "close_mosaic": 10,   # 最后10轮关闭 mosaic 增强
    "amp": False,         # CPU 不支持 AMP
    "fraction": 1.0,
    "profile": False,
    "freeze": None,
    "multi_scale": False,
    "overlap_mask": True,
    "mask_ratio": 4,
    "dropout": 0.0,
    "val_period": 1,
}

# ---- 检测推理配置 ----
DETECT_CONFIG = {
    "conf": 0.25,         # 置信度阈值
    "iou": 0.45,          # NMS IoU 阈值
    "imgsz": 640,
    "device": "cpu",
    "max_det": 300,
    "agnostic_nms": False,
    "augment": False,
    "verbose": False,
}

# ---- 水果蔬菜类别（与 data.yaml 保持一致）----
# 如果用户已有数据集，此处类别会从 data.yaml 动态读取
# 以下为默认示例类别（10种以上）
DEFAULT_CLASSES = [
    "apple",        # 苹果
    "banana",       # 香蕉
    "orange",       # 橙子
    "tomato",       # 番茄
    "carrot",       # 胡萝卜
    "cucumber",     # 黄瓜
    "grape",        # 葡萄
    "watermelon",   # 西瓜
    "strawberry",   # 草莓
    "pear",         # 梨
    "broccoli",     # 西兰花
    "pepper",       # 辣椒
]

# ---- 类别中文映射 ----
CLASS_CN_MAP = {
    "apple": "苹果",
    "banana": "香蕉",
    "orange": "橙子",
    "tomato": "番茄",
    "carrot": "胡萝卜",
    "cucumber": "黄瓜",
    "grape": "葡萄",
    "watermelon": "西瓜",
    "strawberry": "草莓",
    "pear": "梨",
    "broccoli": "西兰花",
    "pepper": "辣椒",
}

# ---- 可视化配置 ----
VIZ_CONFIG = {
    "box_thickness": 2,
    "font_scale": 0.6,
    "font_thickness": 2,
    "alpha": 0.3,         # 标注框透明度
}

# ---- 颜色列表（BGR格式，用于不同类别）----
COLORS = [
    (255, 56, 56),   (255, 157, 151), (255, 112, 31),  (255, 178, 29),
    (207, 210, 49),  (72, 249, 10),   (146, 204, 23),  (61, 219, 134),
    (26, 147, 52),   (0, 212, 187),   (44, 153, 168),  (0, 194, 255),
    (52, 69, 147),   (100, 115, 255), (0, 24, 236),    (132, 56, 255),
    (82, 0, 133),    (203, 56, 255),  (255, 149, 200), (255, 55, 199),
]
