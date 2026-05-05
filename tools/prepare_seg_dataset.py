import argparse
from datetime import datetime
from pathlib import Path

from dataset_utils import (
    copy_prepared_client,
    scan_image_mask_pairs,
    scan_report_to_dict,
    setup_logger,
    split_samples,
    write_json,
)
from path_manager import (
    CLIENT_B_TRAIN_RATIO,
    PREPARE_LOG_PATH,
    PREPARED_DATA_ROOT,
    RAW_DATA_ROOT,
    ensure_project_dirs,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="准备 crop_lodging 联邦学习功能测试语义分割数据集")
    parser.add_argument("--source", default=str(RAW_DATA_ROOT), help="原始数据目录")
    parser.add_argument("--output", default=str(PREPARED_DATA_ROOT), help="prepared 输出目录")
    parser.add_argument("--seed", type=int, default=42, help="固定随机种子")
    parser.add_argument("--client-b-ratio", type=float, default=CLIENT_B_TRAIN_RATIO, help="客户端 B 使用总样本池的比例")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_project_dirs()
    logger = setup_logger("prepare_seg_dataset", PREPARE_LOG_PATH)

    source_root = Path(args.source)
    output_root = Path(args.output)
    if not 0 < args.client_b_ratio <= 1:
        raise ValueError(f"--client-b-ratio 必须在 (0, 1] 范围内，当前值: {args.client_b_ratio}")

    logger.info("========== crop_lodging 联邦学习功能测试数据准备开始 ==========")
    logger.info("开始时间: %s", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    logger.info("原始数据目录: %s", source_root)
    logger.info("输出目录: %s", output_root)
    logger.info("随机种子: %s", args.seed)
    logger.info("新规则: client_a 使用全部成功配对样本；client_b 使用打乱后样本池的 %.2f。", args.client_b_ratio)
    logger.info("当前不再单独生成 val/test；训练时如框架需要 val，则 train 兼作 val。")

    samples, scan_report = scan_image_mask_pairs(source_root, logger)
    split_map = split_samples(samples, seed=args.seed, client_b_ratio=args.client_b_ratio)

    output_root.mkdir(parents=True, exist_ok=True)
    client_a_meta = copy_prepared_client(output_root / "client_a", split_map["a"], logger)
    client_b_meta = copy_prepared_client(output_root / "client_b", split_map["b"], logger)

    report = {
        **scan_report_to_dict(scan_report),
        "seed": args.seed,
        "client_a_train_count": client_a_meta["splits"]["train"]["count"],
        "client_b_train_count": client_b_meta["splits"]["train"]["count"],
        "client_b_ratio": args.client_b_ratio,
        "has_val": False,
        "has_test": False,
        "val_strategy_for_training": "train_as_val",
        "purpose": "联邦学习功能测试：A 使用全部样本，B 使用四分之三样本，以得到两个不同权重版本。",
        "output_root": str(output_root),
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    write_json(output_root / "split_report.json", report)

    logger.info("切分报告已生成: %s", output_root / "split_report.json")
    logger.info("client_a train 样本数: %s", report["client_a_train_count"])
    logger.info("client_b train 样本数: %s", report["client_b_train_count"])
    logger.info("========== crop_lodging 联邦学习功能测试数据准备完成 ==========")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        logger = setup_logger("prepare_seg_dataset_error", PREPARE_LOG_PATH)
        logger.exception("数据准备失败: %s", exc)
        raise SystemExit(f"数据准备失败: {exc}")
