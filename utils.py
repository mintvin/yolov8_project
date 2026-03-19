
# ============================================================
# 工具函数模块
# ============================================================

import os
import yaml
import shutil
import random
import cv2
import numpy as np
from pathlib import Path
from config import (
    DATASET_DIR, IMAGES_DIR, LABELS_DIR, DATA_YAML,
    DEFAULT_CLASSES, CLASS_CN_MAP, COLORS, VIZ_CONFIG
)


# ------------------------------------------------------------------ #
#  数据集相关工具
# ------------------------------------------------------------------ #

def check_dataset_structure(dataset_dir: str) -> dict:
    """
    检查数据集目录结构是否合法。
    支持两种结构：
      1. 标准 YOLO 结构：images/train, images/val, labels/train, labels/val
      2. 简单结构：images/, labels/（自动划分）
    返回检查结果字典。
    """
    result = {
        "valid": False,
        "structure": None,
        "message": "",
        "train_images": 0,
        "val_images": 0,
        "classes": [],
    }

    dataset_path = Path(dataset_dir)
    if not dataset_path.exists():
        result["message"] = f"数据集目录不存在：{dataset_dir}"
        return result

    # 检查标准结构
    train_img = dataset_path / "images" / "train"
    val_img = dataset_path / "images" / "val"
    train_lbl = dataset_path / "labels" / "train"
    val_lbl = dataset_path / "labels" / "val"

    if train_img.exists() and val_img.exists():
        result["structure"] = "standard"
        result["train_images"] = len(list(train_img.glob("*.jpg")) +
                                    list(train_img.glob("*.png")) +
                                    list(train_img.glob("*.jpeg")))
        result["val_images"] = len(list(val_img.glob("*.jpg")) +
                                   list(val_img.glob("*.png")) +
                                   list(val_img.glob("*.jpeg")))
        result["valid"] = result["train_images"] > 0
        result["message"] = (
            f"标准结构 ✓ | 训练集：{result['train_images']} 张 | "
            f"验证集：{result['val_images']} 张"
        )
    else:
        # 检查简单结构
        simple_img = dataset_path / "images"
        simple_lbl = dataset_path / "labels"
        if simple_img.exists() and simple_lbl.exists():
            all_imgs = (list(simple_img.glob("*.jpg")) +
                        list(simple_img.glob("*.png")) +
                        list(simple_img.glob("*.jpeg")))
            result["structure"] = "simple"
            result["train_images"] = len(all_imgs)
            result["valid"] = len(all_imgs) > 0
            result["message"] = (
                f"简单结构（需划分）| 共 {len(all_imgs)} 张图像"
            )
        else:
            result["message"] = "未找到有效的 images/ 目录，请检查数据集结构"

    # 读取 data.yaml 中的类别
    yaml_path = dataset_path / "data.yaml"
    if yaml_path.exists():
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        result["classes"] = data.get("names", [])

    return result


def split_dataset(dataset_dir: str, train_ratio: float = 0.8,
                  seed: int = 42) -> dict:
    """
    将简单结构数据集划分为 train/val。
    返回划分结果。
    """
    dataset_path = Path(dataset_dir)
    src_img = dataset_path / "images"
    src_lbl = dataset_path / "labels"

    all_imgs = (list(src_img.glob("*.jpg")) +
                list(src_img.glob("*.png")) +
                list(src_img.glob("*.jpeg")))

    random.seed(seed)
    random.shuffle(all_imgs)
    split_idx = int(len(all_imgs) * train_ratio)
    train_imgs = all_imgs[:split_idx]
    val_imgs = all_imgs[split_idx:]

    for split, imgs in [("train", train_imgs), ("val", val_imgs)]:
        (dataset_path / "images" / split).mkdir(parents=True, exist_ok=True)
        (dataset_path / "labels" / split).mkdir(parents=True, exist_ok=True)
        for img_path in imgs:
            # 移动图像
            dst_img = dataset_path / "images" / split / img_path.name
            shutil.copy2(img_path, dst_img)
            # 移动对应标签
            lbl_path = src_lbl / (img_path.stem + ".txt")
            if lbl_path.exists():
                dst_lbl = dataset_path / "labels" / split / lbl_path.name
                shutil.copy2(lbl_path, dst_lbl)

    return {
        "train": len(train_imgs),
        "val": len(val_imgs),
        "message": f"划分完成：训练集 {len(train_imgs)} 张，验证集 {len(val_imgs)} 张"
    }


def generate_data_yaml(dataset_dir: str, class_names: list) -> str:
    """
    自动生成 data.yaml 文件。
    返回生成的 yaml 文件路径。
    """
    dataset_path = Path(dataset_dir)
    yaml_path = dataset_path / "data.yaml"

    data = {
        "path": str(dataset_path.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": len(class_names),
        "names": class_names,
    }

    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(data, f, allow_unicode=True, default_flow_style=False)

    return str(yaml_path)


def load_data_yaml(yaml_path: str) -> dict:
    """读取 data.yaml，返回配置字典。"""
    if not os.path.exists(yaml_path):
        return {}
    with open(yaml_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def get_class_names(yaml_path: str) -> list:
    """从 data.yaml 中读取类别名称列表。"""
    data = load_data_yaml(yaml_path)
    return data.get("names", DEFAULT_CLASSES)


# ------------------------------------------------------------------ #
#  可视化工具
# ------------------------------------------------------------------ #

def get_color(class_id: int) -> tuple:
    """根据类别 ID 返回 BGR 颜色。"""
    return COLORS[class_id % len(COLORS)]


def draw_detections(image: np.ndarray, detections: list,
                    class_names: list) -> np.ndarray:
    """
    在图像上绘制检测结果。
    detections: list of dict，每个元素包含 {box, conf, cls}
    返回绘制后的图像（RGB格式）。
    """
    img = image.copy()
    thickness = VIZ_CONFIG["box_thickness"]
    font_scale = VIZ_CONFIG["font_scale"]
    font_thickness = VIZ_CONFIG["font_thickness"]

    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det["box"]]
        cls_id = int(det["cls"])
        conf = float(det["conf"])
        color = get_color(cls_id)

        # 绘制边界框
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)

        # 构建标签文字
        cls_name = class_names[cls_id] if cls_id < len(class_names) else str(cls_id)
        cn_name = CLASS_CN_MAP.get(cls_name, cls_name)
        label = f"{cn_name} {conf:.2f}"

        # 绘制标签背景
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                       font_scale, font_thickness)
        cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)

        # 绘制标签文字
        cv2.putText(img, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    (255, 255, 255), font_thickness, cv2.LINE_AA)

    return img


def count_detections(detections: list, class_names: list) -> dict:
    """
    统计各类别检测数量。
    返回 {类别名: 数量} 字典。
    """
    counts = {}
    for det in detections:
        cls_id = int(det["cls"])
        cls_name = class_names[cls_id] if cls_id < len(class_names) else str(cls_id)
        cn_name = CLASS_CN_MAP.get(cls_name, cls_name)
        counts[cn_name] = counts.get(cn_name, 0) + 1
    return counts


def parse_yolo_results(results) -> list:
    """
    解析 YOLOv8 推理结果为统一格式。
    返回 list of dict: [{box, conf, cls}, ...]
    """
    detections = []
    if results is None:
        return detections

    for result in results:
        if result.boxes is None:
            continue
        boxes = result.boxes
        for i in range(len(boxes)):
            xyxy = boxes.xyxy[i].cpu().numpy()
            conf = float(boxes.conf[i].cpu().numpy())
            cls = int(boxes.cls[i].cpu().numpy())
            detections.append({
                "box": xyxy.tolist(),
                "conf": conf,
                "cls": cls,
            })
    return detections


# ------------------------------------------------------------------ #
#  训练结果解析
# ------------------------------------------------------------------ #

def parse_training_results(results_csv: str) -> dict:
    """
    解析训练结果 CSV 文件，提取关键指标。
    返回包含各指标列表的字典。
    """
    import csv
    metrics = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "precision": [],
        "recall": [],
        "mAP50": [],
        "mAP50_95": [],
    }

    if not os.path.exists(results_csv):
        return metrics

    with open(results_csv, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # YOLOv8 results.csv 列名处理（去除空格）
            row = {k.strip(): v.strip() for k, v in row.items()}
            try:
                metrics["epoch"].append(int(float(row.get("epoch", 0))))
                # 训练损失（box + cls + dfl 之和）
                box_loss = float(row.get("train/box_loss", 0))
                cls_loss = float(row.get("train/cls_loss", 0))
                dfl_loss = float(row.get("train/dfl_loss", 0))
                metrics["train_loss"].append(box_loss + cls_loss + dfl_loss)
                # 验证损失
                vbox = float(row.get("val/box_loss", 0))
                vcls = float(row.get("val/cls_loss", 0))
                vdfl = float(row.get("val/dfl_loss", 0))
                metrics["val_loss"].append(vbox + vcls + vdfl)
                metrics["precision"].append(float(row.get("metrics/precision(B)", 0)))
                metrics["recall"].append(float(row.get("metrics/recall(B)", 0)))
                metrics["mAP50"].append(float(row.get("metrics/mAP50(B)", 0)))
                metrics["mAP50_95"].append(float(row.get("metrics/mAP50-95(B)", 0)))
            except (ValueError, KeyError):
                continue

    return metrics


def find_best_weights(runs_dir: str) -> str:
    """
    在 runs 目录中查找最优权重文件（best.pt）。
    返回权重文件路径，未找到返回空字符串。
    """
    runs_path = Path(runs_dir)
    if not runs_path.exists():
        return ""

    # 搜索所有 best.pt
    best_files = list(runs_path.rglob("best.pt"))
    if not best_files:
        return ""

    # 返回最新修改的 best.pt
    best_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return str(best_files[0])


def get_model_info(model_path: str) -> dict:
    """获取模型基本信息。"""
    info = {
        "path": model_path,
        "exists": False,
        "size_mb": 0,
        "modified": "",
    }
    if os.path.exists(model_path):
        stat = os.stat(model_path)
        info["exists"] = True
        info["size_mb"] = round(stat.st_size / 1024 / 1024, 2)
        from datetime import datetime
        info["modified"] = datetime.fromtimestamp(
            stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
    return info
