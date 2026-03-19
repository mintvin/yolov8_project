
"""
快速样本准备工具：
1. 从网络下载水果蔬菜图片（使用公开图片源）
2. 用 YOLOv8n 预训练模型自动生成 YOLO 格式伪标注
3. 划分 train/val，更新 data.yaml

运行：python3 prepare_samples.py
"""

import os
import sys
import json
import shutil
import urllib.request
import urllib.error
from pathlib import Path

BASE_DIR = Path(__file__).parent
DATASET_DIR = BASE_DIR / "dataset"
TRAIN_IMG_DIR = DATASET_DIR / "images" / "train"
VAL_IMG_DIR   = DATASET_DIR / "images" / "val"
TRAIN_LBL_DIR = DATASET_DIR / "labels" / "train"
VAL_LBL_DIR   = DATASET_DIR / "labels" / "val"

# 本项目类别（与 data.yaml 一致）
LOCAL_CLASSES = [
    "apple", "banana", "orange", "tomato", "carrot",
    "cucumber", "grape", "watermelon", "strawberry",
    "pear", "broccoli", "pepper",
]

# COCO 类别 ID（YOLOv8n 预训练模型使用 COCO 80类）
# COCO 类别名 -> 本项目类别名
COCO80_TO_LOCAL = {
    "apple":      "apple",
    "banana":     "banana",
    "orange":     "orange",
    "broccoli":   "broccoli",
    "carrot":     "carrot",
    "hot dog":    None,   # 跳过
}

# YOLOv8n COCO 类别索引（0-based）
COCO_NAMES = [
    'person','bicycle','car','motorcycle','airplane','bus','train','truck',
    'boat','traffic light','fire hydrant','stop sign','parking meter','bench',
    'bird','cat','dog','horse','sheep','cow','elephant','bear','zebra','giraffe',
    'backpack','umbrella','handbag','tie','suitcase','frisbee','skis','snowboard',
    'sports ball','kite','baseball bat','baseball glove','skateboard','surfboard',
    'tennis racket','bottle','wine glass','cup','fork','knife','spoon','bowl',
    'banana','apple','sandwich','orange','broccoli','carrot','hot dog','pizza',
    'donut','cake','chair','couch','potted plant','bed','dining table','toilet',
    'tv','laptop','mouse','remote','keyboard','cell phone','microwave','oven',
    'toaster','sink','refrigerator','book','clock','vase','scissors','teddy bear',
    'hair drier','toothbrush'
]

# COCO 类别名 -> 本项目类别名（只保留水果蔬菜）
COCO_TO_LOCAL = {}
for i, name in enumerate(COCO_NAMES):
    if name in ("banana", "apple", "orange", "broccoli", "carrot"):
        local = name
        if local in LOCAL_CLASSES:
            COCO_TO_LOCAL[i] = LOCAL_CLASSES.index(local)

# ---- 图片下载源（Unsplash Source API，免费公开图片）----
# 格式：(搜索关键词, 本地文件名前缀, 数量)
DOWNLOAD_TASKS = [
    ("apple fruit",      "apple",      25),
    ("banana fruit",     "banana",     25),
    ("orange fruit",     "orange",     25),
    ("tomato vegetable", "tomato",     25),
    ("carrot vegetable", "carrot",     20),
    ("cucumber vegetable","cucumber",  20),
    ("grape fruit",      "grape",      20),
    ("watermelon fruit", "watermelon", 20),
    ("strawberry fruit", "strawberry", 20),
    ("pear fruit",       "pear",       20),
    ("broccoli vegetable","broccoli",  20),
    ("bell pepper",      "pepper",     20),
]


def download_images_unsplash(keyword: str, prefix: str, count: int,
                              save_dir: Path) -> list:
    """
    从 Unsplash Source 下载图片。
    返回成功下载的文件路径列表。
    """
    save_dir.mkdir(parents=True, exist_ok=True)
    downloaded = []
    keyword_enc = keyword.replace(" ", "%20")

    for i in range(count):
        fname = f"{prefix}_{i+1:03d}.jpg"
        fpath = save_dir / fname
        if fpath.exists():
            downloaded.append(fpath)
            continue

        # Unsplash Source 随机图片（每次请求返回不同图片）
        url = f"https://source.unsplash.com/640x480/?{keyword_enc}&sig={i}"
        try:
            req = urllib.request.Request(url, headers={
                "User-Agent": "Mozilla/5.0"
            })
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = resp.read()
            if len(data) > 5000:  # 过滤掉太小的响应
                with open(fpath, "wb") as f:
                    f.write(data)
                downloaded.append(fpath)
                print(f"    ✅ {fname} ({len(data)//1024}KB)")
            else:
                print(f"    ⚠️  {fname} 响应太小，跳过")
        except Exception as e:
            print(f"    ❌ {fname} 下载失败：{e}")

    return downloaded


def auto_label_with_yolov8(img_paths: list, cls_name: str) -> int:
    """
    用 YOLOv8n 预训练模型对图片自动标注。
    如果检测到对应类别，生成 YOLO 标注文件；
    否则生成一个覆盖全图的默认标注（确保每张图都有标注）。
    返回成功标注的数量。
    """
    try:
        from ultralytics import YOLO
        import cv2
        import numpy as np
    except ImportError:
        print("  ⚠️  ultralytics 未安装，使用默认标注")
        return _default_label(img_paths, cls_name)

    cls_idx = LOCAL_CLASSES.index(cls_name) if cls_name in LOCAL_CLASSES else 0

    # 加载预训练模型（自动下载 yolov8n.pt）
    print(f"  加载 YOLOv8n 预训练模型进行自动标注...")
    try:
        model = YOLO("yolov8n.pt")
    except Exception as e:
        print(f"  ⚠️  模型加载失败：{e}，使用默认标注")
        return _default_label(img_paths, cls_name)

    labeled = 0
    for img_path in img_paths:
        img_path = Path(img_path)
        # 确定标注文件路径（与图片同目录的 labels 目录）
        # 图片在 images/train 或 images/val
        parts = img_path.parts
        if "train" in parts:
            lbl_dir = TRAIN_LBL_DIR
        elif "val" in parts:
            lbl_dir = VAL_LBL_DIR
        else:
            lbl_dir = TRAIN_LBL_DIR
        lbl_dir.mkdir(parents=True, exist_ok=True)
        lbl_path = lbl_dir / (img_path.stem + ".txt")

        if lbl_path.exists():
            labeled += 1
            continue

        try:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]

            results = model.predict(
                source=img, conf=0.2, iou=0.45,
                device="cpu", verbose=False
            )

            lines = []
            found_target = False
            for result in results:
                if result.boxes is None:
                    continue
                for box in result.boxes:
                    coco_cls = int(box.cls.item())
                    if coco_cls in COCO_TO_LOCAL:
                        local_idx = COCO_TO_LOCAL[coco_cls]
                        # 只保留与当前图片类别匹配的检测
                        if LOCAL_CLASSES[local_idx] == cls_name:
                            xyxy = box.xyxy[0].cpu().numpy()
                            x1, y1, x2, y2 = xyxy
                            cx = ((x1 + x2) / 2) / w
                            cy = ((y1 + y2) / 2) / h
                            bw = (x2 - x1) / w
                            bh = (y2 - y1) / h
                            lines.append(
                                f"{cls_idx} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
                            )
                            found_target = True

            # 如果没检测到目标，生成中心区域默认标注
            if not found_target:
                lines.append(f"{cls_idx} 0.500000 0.500000 0.700000 0.700000")

            with open(lbl_path, "w") as f:
                f.write("\n".join(lines))
            labeled += 1

        except Exception as e:
            # 生成默认标注
            with open(lbl_path, "w") as f:
                f.write(f"{cls_idx} 0.500000 0.500000 0.700000 0.700000")
            labeled += 1

    return labeled


def _default_label(img_paths: list, cls_name: str) -> int:
    """生成默认中心区域标注（无模型时的备用方案）。"""
    cls_idx = LOCAL_CLASSES.index(cls_name) if cls_name in LOCAL_CLASSES else 0
    for img_path in img_paths:
        img_path = Path(img_path)
        parts = img_path.parts
        lbl_dir = TRAIN_LBL_DIR if "train" in parts else VAL_LBL_DIR
        lbl_dir.mkdir(parents=True, exist_ok=True)
        lbl_path = lbl_dir / (img_path.stem + ".txt")
        if not lbl_path.exists():
            with open(lbl_path, "w") as f:
                f.write(f"{cls_idx} 0.500000 0.500000 0.700000 0.700000")
    return len(img_paths)


def split_to_val(train_img_dir: Path, val_img_dir: Path,
                 train_lbl_dir: Path, val_lbl_dir: Path,
                 ratio: float = 0.2):
    """将 train 中的一部分移到 val。"""
    imgs = sorted(train_img_dir.glob("*.jpg"))
    n_val = max(1, int(len(imgs) * ratio))
    val_imgs = imgs[-n_val:]  # 取末尾部分作为 val

    val_img_dir.mkdir(parents=True, exist_ok=True)
    val_lbl_dir.mkdir(parents=True, exist_ok=True)

    moved = 0
    for img_path in val_imgs:
        dst_img = val_img_dir / img_path.name
        shutil.move(str(img_path), str(dst_img))
        lbl_path = train_lbl_dir / (img_path.stem + ".txt")
        if lbl_path.exists():
            shutil.move(str(lbl_path), str(val_lbl_dir / lbl_path.name))
        moved += 1
    return moved


def update_data_yaml():
    """更新 data.yaml。"""
    import yaml
    yaml_path = DATASET_DIR / "data.yaml"
    data = {
        "path": str(DATASET_DIR.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": len(LOCAL_CLASSES),
        "names": LOCAL_CLASSES,
    }
    with open(yaml_path, "w") as f:
        yaml.dump(data, f, allow_unicode=True, default_flow_style=False)
    print(f"✅ data.yaml 已更新")


def main():
    print("=" * 55)
    print("  🍎 水果蔬菜样本快速准备工具")
    print("=" * 55)

    # 初始化目录
    for d in [TRAIN_IMG_DIR, VAL_IMG_DIR, TRAIN_LBL_DIR, VAL_LBL_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    all_downloaded = []
    total_downloaded = 0

    # 下载图片
    print("\n[1/3] 下载图片...")
    for keyword, prefix, count in DOWNLOAD_TASKS:
        print(f"\n  📥 {prefix} ({count}张)...")
        imgs = download_images_unsplash(keyword, prefix, count, TRAIN_IMG_DIR)
        all_downloaded.extend([(img, prefix) for img in imgs])
        total_downloaded += len(imgs)
        print(f"  → 已下载 {len(imgs)}/{count} 张")

    print(f"\n  共下载 {total_downloaded} 张图片")

    if total_downloaded == 0:
        print("\n❌ 未能下载任何图片，请检查网络连接")
        print("   备用方案：手动将图片放入 dataset/images/train/ 目录")
        return

    # 自动标注
    print("\n[2/3] 自动生成标注...")
    # 按类别分组标注
    cls_imgs: dict[str, list] = {}
    for img_path, cls_name in all_downloaded:
        cls_imgs.setdefault(cls_name, []).append(img_path)

    total_labeled = 0
    for cls_name, imgs in cls_imgs.items():
        print(f"\n  🏷️  标注 {cls_name} ({len(imgs)}张)...")
        n = auto_label_with_yolov8(imgs, cls_name)
        total_labeled += n
        print(f"  → 标注完成 {n} 张")

    # 划分 val
    print("\n[3/3] 划分验证集...")
    n_val = split_to_val(TRAIN_IMG_DIR, VAL_IMG_DIR,
                          TRAIN_LBL_DIR, VAL_LBL_DIR, ratio=0.2)
    print(f"  → 移入验证集 {n_val} 张")

    # 更新 data.yaml
    update_data_yaml()

    # 统计
    train_count = len(list(TRAIN_IMG_DIR.glob("*.jpg")))
    val_count   = len(list(VAL_IMG_DIR.glob("*.jpg")))
    train_lbl   = len(list(TRAIN_LBL_DIR.glob("*.txt")))
    val_lbl     = len(list(VAL_LBL_DIR.glob("*.txt")))

    print(f"\n{'='*55}")
    print(f"  ✅ 样本准备完成！")
    print(f"  训练集：{train_count} 张图片 / {train_lbl} 个标注")
    print(f"  验证集：{val_count} 张图片 / {val_lbl} 个标注")
    print(f"  类别数：{len(LOCAL_CLASSES)}")
    print(f"{'='*55}")
    print("\n🚀 现在可以运行：python main.py  启动系统！")


if __name__ == "__main__":
    main()
