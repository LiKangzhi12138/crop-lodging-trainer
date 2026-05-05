import json
import logging
import random
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
MASK_SUFFIX = "_mask.png"
CLASS_NAMES = ["Lodged"]
TRAIN_SPLIT_NAME = "train"


@dataclass(frozen=True)
class SegSample:
    key: str
    image_path: Path
    mask_path: Path

    @property
    def image_name(self) -> str:
        return self.image_path.name

    @property
    def mask_name(self) -> str:
        return self.mask_path.name


@dataclass
class ScanReport:
    source_root: str
    total_image_files: int
    total_mask_files: int
    paired_count: int
    missing_mask_images: List[str]
    orphan_mask_files: List[str]
    duplicate_image_keys: Dict[str, List[str]]
    duplicate_mask_keys: Dict[str, List[str]]


def setup_logger(name: str, log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _relative(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root)).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


def _image_key(path: Path) -> str:
    return path.stem


def _mask_key(path: Path) -> str:
    stem = path.stem
    if not stem.endswith("_mask"):
        return stem
    return stem[: -len("_mask")]


def _collect_by_key(paths: Iterable[Path], key_fn) -> Dict[str, List[Path]]:
    by_key: Dict[str, List[Path]] = {}
    for path in paths:
        by_key.setdefault(key_fn(path), []).append(path)
    return by_key


def scan_image_mask_pairs(source_root: Path, logger: logging.Logger) -> Tuple[List[SegSample], ScanReport]:
    if not source_root.exists():
        raise FileNotFoundError(f"原始数据目录不存在: {source_root}")
    if not source_root.is_dir():
        raise NotADirectoryError(f"原始数据路径不是目录: {source_root}")

    all_files = [p for p in source_root.rglob("*") if p.is_file()]
    mask_files = sorted(
        [
            p
            for p in all_files
            if p.name.lower().endswith(MASK_SUFFIX) and p.suffix.lower() == ".png"
        ],
        key=lambda p: _relative(p, source_root),
    )
    image_files = sorted(
        [
            p
            for p in all_files
            if p.suffix.lower() in IMAGE_SUFFIXES and not p.name.lower().endswith(MASK_SUFFIX)
        ],
        key=lambda p: _relative(p, source_root),
    )

    logger.info("扫描原始数据目录: %s", source_root)
    logger.info("总原图数: %s", len(image_files))
    logger.info("总 mask 数: %s", len(mask_files))

    if not image_files:
        raise RuntimeError(f"没有扫描到原图，请检查目录和后缀 {sorted(IMAGE_SUFFIXES)}: {source_root}")
    if not mask_files:
        raise RuntimeError(f"没有扫描到 mask，请确认 mask 文件以 {MASK_SUFFIX} 结尾: {source_root}")

    images_by_key = _collect_by_key(image_files, _image_key)
    masks_by_key = _collect_by_key(mask_files, _mask_key)
    duplicate_image_keys = {
        key: [_relative(path, source_root) for path in paths]
        for key, paths in images_by_key.items()
        if len(paths) > 1
    }
    duplicate_mask_keys = {
        key: [_relative(path, source_root) for path in paths]
        for key, paths in masks_by_key.items()
        if len(paths) > 1
    }

    usable_image_keys = {key for key, paths in images_by_key.items() if len(paths) == 1}
    usable_mask_keys = {key for key, paths in masks_by_key.items() if len(paths) == 1}
    paired_keys = sorted(usable_image_keys & usable_mask_keys)

    samples = [
        SegSample(key=key, image_path=images_by_key[key][0], mask_path=masks_by_key[key][0])
        for key in paired_keys
    ]

    missing_mask_images = [
        _relative(images_by_key[key][0], source_root)
        for key in sorted(usable_image_keys - usable_mask_keys)
    ]
    orphan_mask_files = [
        _relative(masks_by_key[key][0], source_root)
        for key in sorted(usable_mask_keys - usable_image_keys)
    ]

    report = ScanReport(
        source_root=str(source_root),
        total_image_files=len(image_files),
        total_mask_files=len(mask_files),
        paired_count=len(samples),
        missing_mask_images=missing_mask_images,
        orphan_mask_files=orphan_mask_files,
        duplicate_image_keys=duplicate_image_keys,
        duplicate_mask_keys=duplicate_mask_keys,
    )

    logger.info("成功配对数: %s", report.paired_count)
    logger.info("缺失 mask 的原图数: %s", len(missing_mask_images))
    logger.info("缺失原图的 mask 数: %s", len(orphan_mask_files))
    logger.info("重复原图 key 数: %s", len(duplicate_image_keys))
    logger.info("重复 mask key 数: %s", len(duplicate_mask_keys))

    if missing_mask_images:
        logger.info("缺失 mask 的原图列表: %s", missing_mask_images)
    if orphan_mask_files:
        logger.info("缺失原图的 mask 列表: %s", orphan_mask_files)
    if duplicate_image_keys:
        logger.info("重复原图列表: %s", duplicate_image_keys)
    if duplicate_mask_keys:
        logger.info("重复 mask 列表: %s", duplicate_mask_keys)

    if not samples:
        raise RuntimeError("成功配对样本为 0：没有找到可用的一一对应原图和 mask")
    return samples, report


def split_samples(
    samples: Sequence[SegSample],
    seed: int,
    client_b_ratio: float = 0.75,
) -> Dict[str, Dict[str, List[SegSample]]]:
    """联邦功能测试切分：A 使用全部样本，B 使用打乱后样本池的 3/4。"""
    shuffled = list(samples)
    random.Random(seed).shuffle(shuffled)
    client_b_count = max(1, int(len(shuffled) * client_b_ratio))

    return {
        "a": {TRAIN_SPLIT_NAME: shuffled},
        "b": {TRAIN_SPLIT_NAME: shuffled[:client_b_count]},
    }


def reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def copy_prepared_client(
    client_root: Path,
    split_map: Dict[str, List[SegSample]],
    logger: logging.Logger,
) -> dict:
    reset_dir(client_root)
    meta = {
        "client_root": str(client_root),
        "class_names": CLASS_NAMES,
        "purpose": "联邦学习功能测试：仅生成 train；训练时 train 可兼作 val。",
        "splits": {},
    }

    for split_name, samples in split_map.items():
        image_dir = client_root / split_name / "images"
        mask_dir = client_root / split_name / "masks"
        image_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)

        records = []
        for sample in samples:
            image_dst = image_dir / sample.image_name
            mask_dst = mask_dir / sample.mask_name
            shutil.copy2(sample.image_path, image_dst)
            shutil.copy2(sample.mask_path, mask_dst)
            records.append(
                {
                    "key": sample.key,
                    "image": sample.image_name,
                    "mask": sample.mask_name,
                }
            )

        meta["splits"][split_name] = {
            "count": len(records),
            "records": records,
        }
        logger.info("%s/%s 样本数: %s", client_root.name, split_name, len(records))

    write_json(client_root / "dataset_meta.json", meta)
    return meta


def count_prepared_samples(client_root: Path) -> Dict[str, int]:
    image_dir = client_root / TRAIN_SPLIT_NAME / "images"
    return {
        TRAIN_SPLIT_NAME: len(
            [
                p
                for p in image_dir.glob("*")
                if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
            ]
        )
    }


def validate_prepared_client(client_root: Path) -> None:
    if not client_root.exists():
        raise FileNotFoundError(f"prepared 客户端目录不存在，请先运行数据准备脚本: {client_root}")
    image_dir = client_root / TRAIN_SPLIT_NAME / "images"
    mask_dir = client_root / TRAIN_SPLIT_NAME / "masks"
    if not image_dir.exists():
        raise FileNotFoundError(f"缺少 train/images 目录: {image_dir}")
    if not mask_dir.exists():
        raise FileNotFoundError(f"缺少 train/masks 目录: {mask_dir}")


def mask_path_for_image(image_path: Path, mask_dir: Path) -> Path:
    return mask_dir / f"{image_path.stem}_mask.png"


def mask_to_yolo_lines(mask_path: Path, image_path: Path, class_id: int = 0) -> List[str]:
    try:
        import cv2
        import numpy as np
    except Exception as exc:
        raise RuntimeError(
            "缺少 OpenCV/Numpy，无法把 mask 转成 YOLOv8-seg 标签。"
            "请先执行: pip install -r requirements.txt"
        ) from exc

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"无法读取原图: {image_path}")
    height, width = image.shape[:2]

    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise RuntimeError(f"无法读取 mask: {mask_path}")
    if mask.ndim == 3:
        binary = np.any(mask[:, :, :3] > 0, axis=2).astype(np.uint8) * 255
    else:
        binary = (mask > 0).astype(np.uint8) * 255

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lines: List[str] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 10:
            continue
        epsilon = max(1.0, 0.002 * cv2.arcLength(contour, True))
        approx = cv2.approxPolyDP(contour, epsilon, True)
        points = approx.reshape(-1, 2)
        if len(points) < 3:
            continue

        normalized = []
        for x, y in points:
            nx = min(max(float(x) / width, 0.0), 1.0)
            ny = min(max(float(y) / height, 0.0), 1.0)
            normalized.extend([f"{nx:.6f}", f"{ny:.6f}"])
        lines.append(f"{class_id} " + " ".join(normalized))
    return lines


def build_yolo_seg_dataset(
    prepared_client_root: Path,
    yolo_client_root: Path,
    logger: logging.Logger,
) -> Path:
    validate_prepared_client(prepared_client_root)
    reset_dir(yolo_client_root)

    src_image_dir = prepared_client_root / TRAIN_SPLIT_NAME / "images"
    src_mask_dir = prepared_client_root / TRAIN_SPLIT_NAME / "masks"
    dst_image_dir = yolo_client_root / "images" / TRAIN_SPLIT_NAME
    dst_label_dir = yolo_client_root / "labels" / TRAIN_SPLIT_NAME
    dst_image_dir.mkdir(parents=True, exist_ok=True)
    dst_label_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(
        [
            p
            for p in src_image_dir.glob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        ],
        key=lambda p: p.name,
    )
    if not image_paths:
        raise RuntimeError(f"prepared 训练集为空，请重新运行数据准备脚本: {src_image_dir}")

    logger.info(
        "开始转换 YOLOv8-seg 标签: %s/train, 样本数=%s",
        prepared_client_root.name,
        len(image_paths),
    )
    for image_path in image_paths:
        mask_path = mask_path_for_image(image_path, src_mask_dir)
        if not mask_path.exists():
            raise FileNotFoundError(f"找不到 prepared mask: {mask_path}")
        shutil.copy2(image_path, dst_image_dir / image_path.name)
        lines = mask_to_yolo_lines(mask_path, image_path)
        label_path = dst_label_dir / f"{image_path.stem}.txt"
        label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    data_yaml = yolo_client_root / "data.yaml"
    data_yaml.write_text(
        "\n".join(
            [
                f"path: {yolo_client_root.as_posix()}",
                "train: images/train",
                "val: images/train",
                "names:",
                "  0: Lodged",
                "",
            ]
        ),
        encoding="utf-8",
    )
    logger.info("YOLOv8-seg 数据集已生成: %s", yolo_client_root)
    logger.info("当前阶段无独立 val/test；data.yaml 中 val 指向 train，用于联邦学习功能测试训练流程。")
    return data_yaml


def scan_report_to_dict(report: ScanReport) -> dict:
    return asdict(report)
