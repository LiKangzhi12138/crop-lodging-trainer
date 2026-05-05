import argparse
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, List

from dataset_utils import (
    build_yolo_seg_dataset,
    count_prepared_samples,
    setup_logger,
    validate_prepared_client,
)
from path_manager import (
    BASE_MODEL_PATH,
    RUNS_ROOT,
    TRAIN_LOG_PATH,
    ensure_project_dirs,
    final_model_path,
    prepared_client_root,
    yolo_client_root,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练 crop_lodging YOLOv8-seg 客户端模型")
    parser.add_argument("--client", choices=["a", "b", "both"], default="both", help="训练客户端")
    parser.add_argument("--epochs", type=int, default=50, help="训练轮数")
    parser.add_argument("--imgsz", type=int, default=640, help="输入图片尺寸")
    parser.add_argument("--batch", type=int, default=8, help="batch size，GPU 可按显存调大")
    parser.add_argument("--device", default="0", help="训练设备，支持 cpu 或 0")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader workers")
    parser.add_argument("--base-model", default=str(BASE_MODEL_PATH), help="基础 YOLOv8-seg 模型路径")
    return parser.parse_args()


def detect_device(requested_device: str, logger) -> Dict[str, object]:
    try:
        import torch
    except Exception as exc:
        raise RuntimeError(f"无法导入 torch，请先安装 PyTorch。原始错误: {exc}") from exc

    requested = str(requested_device).strip().lower()
    cuda_available = bool(torch.cuda.is_available())
    device_count = torch.cuda.device_count() if cuda_available else 0
    gpu_names: List[str] = []
    if cuda_available:
        for idx in range(device_count):
            try:
                gpu_names.append(torch.cuda.get_device_name(idx))
            except Exception as exc:
                gpu_names.append(f"读取 GPU 名称失败: {exc}")

    logger.info("torch 版本: %s", getattr(torch, "__version__", "unknown"))
    logger.info("torch.cuda.is_available(): %s", cuda_available)
    logger.info("torch.version.cuda: %s", getattr(torch.version, "cuda", None))
    logger.info("CUDA 设备数量: %s", device_count)
    if gpu_names:
        logger.info("GPU 名称列表: %s", gpu_names)

    if requested == "cpu":
        logger.info("当前训练设备: CPU")
        logger.info("原因: 用户通过 --device cpu 指定 CPU 训练")
        return {
            "device": "cpu",
            "device_text": "CPU",
            "gpu_name": "",
            "torch_version": getattr(torch, "__version__", "unknown"),
            "cuda_available": cuda_available,
            "cuda_version": getattr(torch.version, "cuda", None),
        }

    if requested.isdigit():
        device_index = int(requested)
        if not cuda_available:
            raise RuntimeError(
                f"你指定了 --device {device_index}，但当前 PyTorch 未检测到可用 CUDA。"
                "请切换到 --device cpu，或修复 NVIDIA 驱动 / CUDA / PyTorch 环境。"
            )
        if device_index >= device_count:
            raise RuntimeError(
                f"你指定了 --device {device_index}，但当前只检测到 {device_count} 个 CUDA 设备。"
                "请检查设备编号，或切换到 --device cpu。"
            )
        try:
            gpu_name = torch.cuda.get_device_name(device_index)
            torch.cuda.set_device(device_index)
            capability = torch.cuda.get_device_capability(device_index)
        except Exception as exc:
            raise RuntimeError(
                f"你指定了 --device {device_index}，但 CUDA/GPU 环境不可用或不兼容: {exc}。"
                "请切换到 --device cpu，或修复 NVIDIA 驱动 / CUDA / PyTorch 环境。"
            ) from exc

        logger.info("当前训练设备: GPU(%s)", device_index)
        logger.info("GPU 名称: %s", gpu_name)
        logger.info("GPU Compute Capability: %s.%s", capability[0], capability[1])
        return {
            "device": str(device_index),
            "device_text": f"GPU({device_index})",
            "gpu_name": gpu_name,
            "torch_version": getattr(torch, "__version__", "unknown"),
            "cuda_available": cuda_available,
            "cuda_version": getattr(torch.version, "cuda", None),
        }

    raise RuntimeError(f"--device 仅支持 cpu 或 CUDA 设备编号，例如 0。当前值: {requested_device}")


def train_one_client(client: str, args: argparse.Namespace, device_info: Dict[str, object], logger) -> None:
    base_model = Path(args.base_model)
    if not base_model.exists():
        raise FileNotFoundError(f"基础模型不存在: {base_model}")

    p_client_root = prepared_client_root(client)
    validate_prepared_client(p_client_root)
    counts = count_prepared_samples(p_client_root)

    logger.info("========== 开始训练客户端 %s ==========", client.upper())
    logger.info("当前客户端: client_%s", client)
    logger.info("当前训练集样本数: %s", counts["train"])
    logger.info("当前验证集策略: 无独立 val，训练时使用 train 兼作 val。")
    logger.info("当前测试集策略: 无独立 test，本阶段仅用于联邦学习功能测试。")
    logger.info("说明: 这不是严格实验设置，目的是快速得到两个可用于联邦测试的不同权重版本。")
    logger.info("当前基础模型: %s", base_model)
    logger.info("当前设备: %s", device_info["device_text"])
    logger.info("GPU 名称: %s", device_info.get("gpu_name") or "无")
    logger.info("epochs: %s", args.epochs)
    logger.info("batch: %s", args.batch)
    logger.info("workers: %s", args.workers)

    data_yaml = build_yolo_seg_dataset(p_client_root, yolo_client_root(client), logger)
    run_name = f"client_{client}"
    train_output_dir = RUNS_ROOT / run_name
    logger.info("训练输出目录: %s", train_output_dir)

    try:
        from ultralytics import YOLO

        model = YOLO(str(base_model))
        results = model.train(
            data=str(data_yaml),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=device_info["device"],
            workers=args.workers,
            project=str(RUNS_ROOT),
            name=run_name,
            exist_ok=True,
            task="segment",
        )
    except Exception as exc:
        logger.exception("训练失败: %s", exc)
        raise RuntimeError(f"训练失败: {exc}") from exc

    save_dir = Path(getattr(results, "save_dir", train_output_dir))
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.exists():
        fallback = train_output_dir / "weights" / "best.pt"
        best_pt = fallback if fallback.exists() else best_pt
    if not best_pt.exists():
        raise FileNotFoundError(f"best.pt 不存在，无法导出最终模型: {best_pt}")

    export_path = final_model_path(client)
    export_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copy2(best_pt, export_path)
    except Exception as exc:
        logger.exception("模型复制失败: %s", exc)
        raise RuntimeError(f"模型复制失败: {exc}") from exc

    logger.info("best.pt 路径: %s", best_pt)
    logger.info("最终模型导出路径: %s", export_path)
    logger.info("========== 客户端 %s 训练完成 ==========", client.upper())


def main() -> None:
    args = parse_args()
    ensure_project_dirs()
    logger = setup_logger("train_segmentation", TRAIN_LOG_PATH)

    logger.info("========== crop_lodging YOLOv8-seg 训练开始 ==========")
    logger.info("训练开始时间: %s", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    logger.info(
        "命令参数: client=%s, epochs=%s, imgsz=%s, batch=%s, device=%s, workers=%s",
        args.client,
        args.epochs,
        args.imgsz,
        args.batch,
        args.device,
        args.workers,
    )
    logger.info("联邦学习功能测试规则: prepared 只有 train；训练框架需要 val 时，YOLO data.yaml 将 val 指向 train。")

    try:
        device_info = detect_device(args.device, logger)
    except Exception as exc:
        logger.exception("设备检测失败: %s", exc)
        raise RuntimeError(f"设备检测失败: {exc}") from exc

    logger.info("当前实际使用的 device: %s", device_info["device"])
    clients = ["a", "b"] if args.client == "both" else [args.client]
    for client in clients:
        train_one_client(client, args, device_info, logger)

    logger.info("========== crop_lodging YOLOv8-seg 训练全部完成 ==========")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        logger = setup_logger("train_segmentation_error", TRAIN_LOG_PATH)
        logger.exception("训练脚本退出: %s", exc)
        raise SystemExit(f"训练脚本退出: {exc}")
