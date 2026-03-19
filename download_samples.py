
"""
从 COCO 数据集下载水果蔬菜样本图片，并转换为 YOLO 格式标注。
COCO 中包含的水果蔬菜类别：
  banana(46), apple(53), orange(55), broccoli(56),
  carrot(57), hot dog(58 跳过), pizza(59 跳过),
  donut(60 跳过), cake(61 跳过)
我们只取水果蔬菜相关的类别。
"""

import os
import json
import shutil
import urllib.request
from pathlib import Path

# ---- 配置 ----
BASE_DIR = Path(__file__).parent
DATASET_DIR = BASE_DIR / "dataset"
TRAIN_IMG_DIR = DATASET_DIR / "images" / "train"
VAL_IMG_DIR   = DATASET_DIR / "images" / "val"
TRAIN_LBL_DIR = DATASET_DIR / "labels" / "train"
VAL_LBL_DIR   = DATASET_DIR / "labels" / "val"

# COCO 2017 验证集标注（较小，118MB 图片 + 1MB 标注）
COCO_ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
COCO_VAL_URL = "http://images.cocodataset.org/zips/val2017.zip"

# 我们关心的 COCO 类别 ID -> 本项目类别名
# COCO category_id (1-indexed)
COCO_TO_LOCAL = {
    47: "banana",      # banana
    49: "orange",      # orange
    53: "apple",       # apple
    54: "sandwich",    # 跳过
    55: "orange",      # 已映射
    56: "broccoli",    # broccoli
    57: "carrot",      # carrot
    52: "banana",      # 已映射
}

# 精确映射（COCO category name -> 本项目类别名）
COCO_NAME_MAP = {
    "banana":    "banana",
    "apple":     "apple",
    "orange":    "orange",
    "broccoli":  "broccoli",
    "carrot":    "carrot",
    "strawberry": "strawberry",
    "grape":     "grape",
    "watermelon": "watermelon",
    "pear":      "pear",
    "cucumber":  "cucumber",
    "tomato":    "tomato",
    "pepper":    "pepper",
}

# 本项目类别列表（与 data.yaml 一致）
LOCAL_CLASSES = [
    "apple", "banana", "orange", "tomato", "carrot",
    "cucumber", "grape", "watermelon", "strawberry",
    "pear", "broccoli", "pepper",
]

# 每个类别最多下载多少张（train/val 合计）
MAX_PER_CLASS = 30
TRAIN_RATIO   = 0.8


def download_file(url: str, dest: Path, desc: str = ""):
    """下载文件，显示进度。"""
    if dest.exists():
        print(f"  已存在，跳过：{dest.name}")
        return
    print(f"  下载 {desc or dest.name} ...")
    dest.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, dest)
    print(f"  ✅ 完成：{dest}")


def extract_zip(zip_path: Path, dest_dir: Path):
    """解压 zip 文件。"""
    import zipfile
    print(f"  解压 {zip_path.name} -> {dest_dir} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest_dir)
    print(f"  ✅ 解压完成")


def coco_bbox_to_yolo(bbox, img_w, img_h):
    """COCO [x,y,w,h] -> YOLO [cx,cy,w,h] 归一化。"""
    x, y, w, h = bbox
    cx = (x + w / 2) / img_w
    cy = (y + h / 2) / img_h
    nw = w / img_w
    nh = h / img_h
    return cx, cy, nw, nh


def build_samples_from_coco(ann_file: Path, img_src_dir: Path,
                             split: str = "train"):
    """
    从 COCO 标注文件中筛选水果蔬菜图片，
    复制图片并生成 YOLO 格式标注。
    """
    print(f"\n[{split}] 解析标注文件：{ann_file.name}")
    with open(ann_file, "r") as f:
        coco = json.load(f)

    # 建立 category_id -> name 映射
    cat_id_to_name = {c["id"]: c["name"] for c in coco["categories"]}

    # 找出我们需要的 category_id
    target_cat_ids = {
        cid: COCO_NAME_MAP[name]
        for cid, name in cat_id_to_name.items()
        if name in COCO_NAME_MAP
    }
    print(f"  匹配到 COCO 类别：{list(target_cat_ids.values())}")

    if not target_cat_ids:
        print("  ⚠️  未匹配到任何类别，跳过")
        return 0

    # 建立 image_id -> image_info 映射
    img_id_to_info = {img["id"]: img for img in coco["images"]}

    # 按类别收集 image_id（限制数量）
    class_img_ids: dict[str, set] = {cls: set() for cls in LOCAL_CLASSES}
    img_annotations: dict[int, list] = {}  # image_id -> [ann, ...]

    for ann in coco["annotations"]:
        cid = ann["category_id"]
        if cid not in target_cat_ids:
            continue
        local_cls = target_cat_ids[cid]
        iid = ann["image_id"]
        # 限制每类数量
        if len(class_img_ids[local_cls]) < MAX_PER_CLASS:
            class_img_ids[local_cls].add(iid)
        if iid not in img_annotations:
            img_annotations[iid] = []
        img_annotations[iid].append(ann)

    # 收集所有需要处理的 image_id
    all_img_ids = set()
    for ids in class_img_ids.values():
        all_img_ids.update(ids)

    print(f"  共筛选 {len(all_img_ids)} 张图片")

    # 目标目录
    if split == "train":
        img_dst = TRAIN_IMG_DIR
        lbl_dst = TRAIN_LBL_DIR
    else:
        img_dst = VAL_IMG_DIR
        lbl_dst = VAL_LBL_DIR
    img_dst.mkdir(parents=True, exist_ok=True)
    lbl_dst.mkdir(parents=True, exist_ok=True)

    copied = 0
    for iid in all_img_ids:
        img_info = img_id_to_info.get(iid)
        if not img_info:
            continue

        img_file = img_src_dir / img_info["file_name"]
        if not img_file.exists():
            continue

        # 复制图片
        dst_img = img_dst / img_info["file_name"]
        if not dst_img.exists():
            shutil.copy2(img_file, dst_img)

        # 生成 YOLO 标注
        img_w = img_info["width"]
        img_h = img_info["height"]
        anns = img_annotations.get(iid, [])

        label_lines = []
        for ann in anns:
            cid = ann["category_id"]
            if cid not in target_cat_ids:
                continue
            local_cls = target_cat_ids[cid]
            cls_idx = LOCAL_CLASSES.index(local_cls)
            bbox = ann["bbox"]
            if bbox[2] <= 0 or bbox[3] <= 0:
                continue
            cx, cy, nw, nh = coco_bbox_to_yolo(bbox, img_w, img_h)
            # 边界裁剪
            cx = max(0.0, min(1.0, cx))
            cy = max(0.0, min(1.0, cy))
            nw = max(0.001, min(1.0, nw))
            nh = max(0.001, min(1.0, nh))
            label_lines.append(f"{cls_idx} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        if label_lines:
            stem = Path(img_info["file_name"]).stem
            lbl_file = lbl_dst / f"{stem}.txt"
            with open(lbl_file, "w") as f:
                f.write("\n".join(label_lines))
            copied += 1

    print(f"  ✅ 成功处理 {copied} 张图片")
    return copied


def update_data_yaml():
    """更新 data.yaml 中的 path 为绝对路径。"""
    import yaml
    yaml_path = DATASET_DIR / "data.yaml"
    with open(yaml_path, "r") as f:
        data = yaml.safe_load(f)
    data["path"] = str(DATASET_DIR.resolve())
    data["nc"] = len(LOCAL_CLASSES)
    data["names"] = LOCAL_CLASSES
    with open(yaml_path, "w") as f:
        yaml.dump(data, f, allow_unicode=True, default_flow_style=False)
    print(f"✅ data.yaml 已更新：{yaml_path}")


def main():
    print("=" * 55)
    print("  📦 COCO 水果蔬菜样本下载工具")
    print("=" * 55)

    tmp_dir = BASE_DIR / "_coco_tmp"
    tmp_dir.mkdir(exist_ok=True)

    # 1. 下载标注文件（约 241MB）
    ann_zip = tmp_dir / "annotations_trainval2017.zip"
    print("\n[1/3] 下载 COCO 标注文件（约 241MB）...")
    download_file(COCO_ANN_URL, ann_zip, "COCO annotations")

    ann_dir = tmp_dir / "annotations"
    if not ann_dir.exists():
        extract_zip(ann_zip, tmp_dir)

    # 2. 下载验证集图片（约 1GB，可选）
    # 先只用验证集（5000张，较小），从中筛选
    val_zip = tmp_dir / "val2017.zip"
    print("\n[2/3] 下载 COCO val2017 图片（约 1GB）...")
    download_file(COCO_VAL_URL, val_zip, "COCO val2017 images")

    val_img_dir = tmp_dir / "val2017"
    if not val_img_dir.exists():
        extract_zip(val_zip, tmp_dir)

    # 3. 筛选并处理
    print("\n[3/3] 筛选水果蔬菜图片并生成标注...")
    ann_val = ann_dir / "instances_val2017.json"

    # val 集的 80% 作为 train，20% 作为 val（因为只下载了 val2017）
    # 先全部处理到 train，再手动分一部分到 val
    n = build_samples_from_coco(ann_val, val_img_dir, split="train")

    # 将 train 中 20% 移到 val
    train_imgs = list(TRAIN_IMG_DIR.glob("*.jpg"))
    split_idx = int(len(train_imgs) * 0.8)
    val_imgs = train_imgs[split_idx:]
    print(f"\n  划分验证集：{len(val_imgs)} 张")
    for img_path in val_imgs:
        shutil.move(str(img_path), str(VAL_IMG_DIR / img_path.name))
        lbl_path = TRAIN_LBL_DIR / (img_path.stem + ".txt")
        if lbl_path.exists():
            shutil.move(str(lbl_path), str(VAL_LBL_DIR / lbl_path.name))

    # 4. 更新 data.yaml
    update_data_yaml()

    # 统计
    train_count = len(list(TRAIN_IMG_DIR.glob("*.jpg")))
    val_count   = len(list(VAL_IMG_DIR.glob("*.jpg")))
    print(f"\n{'='*55}")
    print(f"  ✅ 样本准备完成！")
    print(f"  训练集：{train_count} 张")
    print(f"  验证集：{val_count} 张")
    print(f"  类别数：{len(LOCAL_CLASSES)}")
    print(f"{'='*55}")
    print("\n现在可以运行 python main.py 启动系统进行训练！")


if __name__ == "__main__":
    main()
