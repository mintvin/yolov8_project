
# ============================================================
# 检测推理模块 - 封装 YOLOv8 推理流程
# ============================================================

import os
import ssl
import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, List, Dict
from PIL import Image
from ultralytics import YOLO
from config import DETECT_CONFIG, RUNS_DIR
from utils import parse_yolo_results, draw_detections, count_detections, get_class_names

# 修复 macOS 上 SSL 证书验证失败导致模型下载报错的问题
ssl._create_default_https_context = ssl._create_unverified_context


class Detector:
    """YOLOv8 检测器，支持图像推理。"""

    def __init__(self, weights_path: str, data_yaml: str = ""):
        """
        初始化检测器。
        weights_path: 模型权重路径（best.pt 或 yolov8n.pt）
        data_yaml: 数据集配置文件路径，用于读取类别名
        """
        self.weights_path = weights_path
        self.model = None
        self.class_names = []
        self._loaded = False
        self._data_yaml = data_yaml

    def load(self) -> Tuple[bool, str]:
        """加载模型，返回 (success, message)。"""
        if not os.path.exists(self.weights_path):
            return False, f"模型文件不存在：{self.weights_path}"
        try:
            self.model = YOLO(self.weights_path)
            # 优先从 data.yaml 读取类别名
            if self._data_yaml and os.path.exists(self._data_yaml):
                self.class_names = get_class_names(self._data_yaml)
            else:
                # 从模型内部读取
                self.class_names = list(self.model.names.values())
            self._loaded = True
            return True, f"模型加载成功 | 类别数：{len(self.class_names)}"
        except Exception as e:
            return False, f"模型加载失败：{str(e)}"

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def detect_image(
        self,
        image: np.ndarray,
        conf: float = None,
        iou: float = None,
    ) -> Tuple[np.ndarray, list, dict]:
        """
        对单张图像进行检测。
        image: BGR 格式 numpy 数组
        返回 (annotated_image_rgb, detections, counts)
        """
        if not self._loaded:
            raise RuntimeError("模型未加载，请先调用 load()")

        cfg = dict(DETECT_CONFIG)
        if conf is not None:
            cfg["conf"] = conf
        if iou is not None:
            cfg["iou"] = iou

        # 推理
        results = self.model.predict(
            source=image,
            conf=cfg["conf"],
            iou=cfg["iou"],
            imgsz=cfg["imgsz"],
            device=cfg["device"],
            max_det=cfg["max_det"],
            verbose=False,
        )

        # 解析结果
        detections = parse_yolo_results(results)

        # 绘制检测框
        annotated = draw_detections(image, detections, self.class_names)

        # BGR -> RGB（Streamlit 显示用）
        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

        # 统计各类别数量
        counts = count_detections(detections, self.class_names)

        return annotated_rgb, detections, counts

    def detect_pil(
        self,
        pil_image: Image.Image,
        conf: float = None,
        iou: float = None,
    ) -> Tuple[np.ndarray, list, dict]:
        """
        对 PIL Image 进行检测（Streamlit 上传图片格式）。
        返回 (annotated_image_rgb, detections, counts)
        """
        # PIL RGB -> numpy BGR
        img_rgb = np.array(pil_image.convert("RGB"))
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        return self.detect_image(img_bgr, conf=conf, iou=iou)


def run_test_on_folder(
    weights_path: str,
    test_dir: str,
    data_yaml: str = "",
    conf: float = 0.25,
    iou: float = 0.45,
    save_results: bool = True,
) -> dict:
    """
    对测试文件夹中的所有图像批量检测。
    返回汇总结果字典。
    """
    result = {
        "success": False,
        "message": "",
        "total_images": 0,
        "total_detections": 0,
        "per_class_counts": {},
        "output_dir": "",
    }

    if not os.path.exists(weights_path):
        result["message"] = f"权重文件不存在：{weights_path}"
        return result

    test_path = Path(test_dir)
    if not test_path.exists():
        result["message"] = f"测试目录不存在：{test_dir}"
        return result

    # 收集图像文件
    img_files = (list(test_path.glob("*.jpg")) +
                 list(test_path.glob("*.png")) +
                 list(test_path.glob("*.jpeg")))
    if not img_files:
        result["message"] = "测试目录中未找到图像文件"
        return result

    try:
        model = YOLO(weights_path)
        if data_yaml and os.path.exists(data_yaml):
            class_names = get_class_names(data_yaml)
        else:
            class_names = list(model.names.values())

        # 输出目录
        output_dir = str(Path(RUNS_DIR) / "test_results")
        if save_results:
            Path(output_dir).mkdir(parents=True, exist_ok=True)

        total_dets = 0
        per_class = {}

        for img_file in img_files:
            img_bgr = cv2.imread(str(img_file))
            if img_bgr is None:
                continue

            results = model.predict(
                source=img_bgr,
                conf=conf,
                iou=iou,
                imgsz=640,
                device="cpu",
                verbose=False,
            )
            dets = parse_yolo_results(results)
            counts = count_detections(dets, class_names)

            total_dets += len(dets)
            for cls_name, cnt in counts.items():
                per_class[cls_name] = per_class.get(cls_name, 0) + cnt

            # 保存标注图像
            if save_results and dets:
                annotated = draw_detections(img_bgr, dets, class_names)
                out_path = Path(output_dir) / img_file.name
                cv2.imwrite(str(out_path), annotated)

        result.update({
            "success": True,
            "message": f"测试完成 | 共 {len(img_files)} 张图像，检测到 {total_dets} 个目标",
            "total_images": len(img_files),
            "total_detections": total_dets,
            "per_class_counts": per_class,
            "output_dir": output_dir if save_results else "",
        })

    except Exception as e:
        result["message"] = f"测试出错：{str(e)}"

    return result
