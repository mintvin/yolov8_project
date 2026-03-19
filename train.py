
# ============================================================
# 训练模块 - 封装 YOLOv8 训练流程
# ============================================================

import os
import ssl
import time
import threading
from pathlib import Path
from typing import Tuple, List, Dict, Optional
from ultralytics import YOLO
from config import MODEL_NAME, RUNS_DIR, TRAIN_CONFIG
from utils import check_dataset_structure, split_dataset, generate_data_yaml

# 修复 macOS 上 SSL 证书验证失败导致模型下载报错的问题
ssl._create_default_https_context = ssl._create_unverified_context


class TrainingCallback:
    """训练回调，用于实时获取训练进度（线程安全）。"""

    def __init__(self):
        self._lock = threading.Lock()
        self._log_lines = []
        self._current_epoch = 0
        self._total_epochs = 0
        self._metrics = {}
        self._finished = False
        self._error = None
        self._stop_requested = False  # 停止训练标志

    def add_log(self, msg: str):
        with self._lock:
            self._log_lines.append(msg)

    def update_epoch(self, epoch: int, total: int, metrics: dict):
        with self._lock:
            self._current_epoch = epoch
            self._total_epochs = total
            self._metrics = metrics.copy()

    def set_finished(self, error=None):
        with self._lock:
            self._finished = True
            self._error = error

    def request_stop(self):
        """请求停止训练。"""
        with self._lock:
            self._stop_requested = True

    @property
    def stop_requested(self):
        with self._lock:
            return self._stop_requested

    @property
    def logs(self):
        with self._lock:
            return list(self._log_lines)

    @property
    def progress(self):
        with self._lock:
            if self._total_epochs == 0:
                return 0.0
            return self._current_epoch / self._total_epochs

    @property
    def current_epoch(self):
        with self._lock:
            return self._current_epoch

    @property
    def total_epochs(self):
        with self._lock:
            return self._total_epochs

    @property
    def metrics(self):
        with self._lock:
            return dict(self._metrics)

    @property
    def finished(self):
        with self._lock:
            return self._finished

    @property
    def error(self):
        with self._lock:
            return self._error


def prepare_dataset(dataset_dir: str, class_names: list,
                    train_ratio: float = 0.8) -> Tuple[bool, str]:
    """
    准备数据集：检查结构，必要时划分 train/val，生成 data.yaml。
    返回 (success, message)。
    """
    # 1. 检查数据集结构
    check = check_dataset_structure(dataset_dir)
    if not check["valid"]:
        return False, f"数据集检查失败：{check['message']}"

    # 2. 如果是简单结构，先划分
    if check["structure"] == "simple":
        split_result = split_dataset(dataset_dir, train_ratio)
        msg = split_result["message"]
    else:
        msg = check["message"]

    # 3. 生成 data.yaml（如果不存在或需要更新）
    yaml_path = Path(dataset_dir) / "data.yaml"
    if not yaml_path.exists() or class_names:
        generate_data_yaml(dataset_dir, class_names)
        msg += f"\n已生成 data.yaml，类别数：{len(class_names)}"

    return True, msg


def run_training(
    dataset_dir: str,
    class_names: list,
    epochs: int = 100,
    batch: int = 8,
    imgsz: int = 640,
    lr0: float = 0.01,
    patience: int = 20,
    callback: TrainingCallback = None,
) -> Tuple[bool, str, str]:
    """
    执行 YOLOv8n 模型训练。
    返回 (success, message, best_weights_path)。
    """
    try:
        # 准备数据集
        ok, msg = prepare_dataset(dataset_dir, class_names)
        if not ok:
            if callback:
                callback.set_finished(error=msg)
            return False, msg, ""

        if callback:
            callback.add_log(f"[数据集] {msg}")

        yaml_path = str(Path(dataset_dir) / "data.yaml")

        # 加载模型
        if callback:
            callback.add_log(f"[模型] 加载 {MODEL_NAME} ...")
        model = YOLO(MODEL_NAME)

        # 构建训练参数
        train_args = dict(TRAIN_CONFIG)
        train_args.update({
            "data": yaml_path,
            "epochs": epochs,
            "batch": batch,
            "imgsz": imgsz,
            "lr0": lr0,
            "patience": patience,
        })

        if callback:
            callback.add_log(
                f"[训练] 开始训练 | epochs={epochs} | batch={batch} | "
                f"imgsz={imgsz} | device=cpu"
            )
            callback._total_epochs = epochs  # 初始化总轮数

        start_time = time.time()

        # 注册 YOLOv8 回调
        if callback:
            def on_train_epoch_end(trainer):
                epoch = trainer.epoch + 1
                metrics = {}
                if hasattr(trainer, "metrics"):
                    metrics = {k: float(v) for k, v in trainer.metrics.items()
                               if isinstance(v, (int, float))}
                callback.update_epoch(epoch, epochs, metrics)
                # 构建日志行
                loss_str = ""
                if hasattr(trainer, "loss"):
                    loss_str = f" | loss={float(trainer.loss):.4f}"
                map50 = metrics.get("metrics/mAP50(B)", 0)
                callback.add_log(
                    f"[Epoch {epoch}/{epochs}]{loss_str} | mAP50={map50:.4f}"
                )
                # 检查停止信号
                if callback.stop_requested:
                    callback.add_log("[停止] 收到停止请求，正在中断训练...")
                    trainer.stop = True  # 通知 YOLOv8 Trainer 停止

            model.add_callback("on_train_epoch_end", on_train_epoch_end)

        # 开始训练
        results = model.train(**train_args)

        elapsed = time.time() - start_time
        elapsed_str = f"{int(elapsed // 60)}分{int(elapsed % 60)}秒"

        # 查找最优权重
        best_pt = Path(RUNS_DIR) / "train" / "weights" / "best.pt"
        best_path = str(best_pt) if best_pt.exists() else ""

        success_msg = (
            f"训练完成！耗时：{elapsed_str}\n"
            f"最优权重：{best_path}"
        )
        if callback:
            callback.add_log(f"[完成] {success_msg}")
            callback.set_finished()

        return True, success_msg, best_path

    except Exception as e:
        err_msg = f"训练出错：{str(e)}"
        if callback:
            callback.add_log(f"[错误] {err_msg}")
            callback.set_finished(error=err_msg)
        return False, err_msg, ""


def run_validation(weights_path: str, dataset_dir: str) -> dict:
    """
    对已训练模型进行验证，返回验证指标字典。
    """
    result = {
        "success": False,
        "message": "",
        "metrics": {},
    }

    if not os.path.exists(weights_path):
        result["message"] = f"权重文件不存在：{weights_path}"
        return result

    yaml_path = str(Path(dataset_dir) / "data.yaml")
    if not os.path.exists(yaml_path):
        result["message"] = f"data.yaml 不存在：{yaml_path}"
        return result

    try:
        model = YOLO(weights_path)
        metrics = model.val(
            data=yaml_path,
            imgsz=640,
            batch=8,
            device="cpu",
            verbose=True,
            plots=True,
            project=RUNS_DIR,
            name="val",
            exist_ok=True,
        )

        # 提取关键指标
        result["success"] = True
        result["metrics"] = {
            "mAP50": round(float(metrics.box.map50), 4),
            "mAP50-95": round(float(metrics.box.map), 4),
            "Precision": round(float(metrics.box.mp), 4),
            "Recall": round(float(metrics.box.mr), 4),
        }
        result["message"] = (
            f"验证完成 | mAP50={result['metrics']['mAP50']:.4f} | "
            f"Precision={result['metrics']['Precision']:.4f} | "
            f"Recall={result['metrics']['Recall']:.4f}"
        )

    except Exception as e:
        result["message"] = f"验证出错：{str(e)}"

    return result
