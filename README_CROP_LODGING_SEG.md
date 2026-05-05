# crop_lodging 语义分割联邦测试训练说明

本项目的原始数据不是 YOLO 检测常见的 `images/labels` 或每张图一个 `.txt` 标签文件，而是“原图 + mask”的语义分割形式：

- 原图示例：`IMG_2490_jpeg_jpg.rf.xxx.jpg`
- mask 示例：`IMG_2490_jpeg_jpg.rf.xxx_mask.png`

脚本会按 `_mask.png` 自动配对，并在训练前自动转换成 YOLOv8-seg 需要的中间 `labels/*.txt` 多边形标注。原始数据不会被污染。

## 新数据规则

当前规则已经不是 A/B 对半切分，也不再单独划分 `val/test`。

- 模型 A：使用全部成功配对样本训练。
- 模型 B：使用全部成功配对样本中的四分之三训练。
- `prepared` 目录只生成 `train/images` 和 `train/masks`。
- 如 Ultralytics 训练流程要求 `val`，脚本会在 YOLO 中间数据的 `data.yaml` 中让 `val` 指向同一批 `train` 数据。

这样做是为了主项目联邦学习功能测试：让两个模型尽可能学到更多数据，同时因为训练样本数量不同，得到两个不同权重版本。这不是严格实验评估设置。

## 数据位置

原始数据应放在：

```bash
D:\workspace\crop-lodging-trainer\datasets\crop_lodging_raw\crop_lodging-1
```

基础模型应放在：

```bash
D:\workspace\crop-lodging-trainer\models\base\yolov8n-seg.pt
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 准备数据

```bash
python tools/prepare_seg_dataset.py
```

输出目录：

```bash
D:\workspace\crop-lodging-trainer\datasets\prepared
```

目录结构：

```text
prepared/
├─ client_a/
│  ├─ train/
│  │  ├─ images/
│  │  └─ masks/
│  └─ dataset_meta.json
├─ client_b/
│  ├─ train/
│  │  ├─ images/
│  │  └─ masks/
│  └─ dataset_meta.json
└─ split_report.json
```

切分报告：

```bash
D:\workspace\crop-lodging-trainer\datasets\prepared\split_report.json
```

## 训练命令

训练客户端 A：

```bash
python tools/train_segmentation.py --client a
```

训练客户端 B：

```bash
python tools/train_segmentation.py --client b
```

顺序训练 A + B：

```bash
python tools/train_segmentation.py --client both
```

## GPU 训练说明

检查 PyTorch 是否识别 GPU：

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA 不可用')"
```

使用 GPU 0 训练：

```bash
python tools/train_segmentation.py --client a --device 0
```

如果执行 `--device 0` 但 GPU 环境异常，脚本会明确报错，不会静默回退到 CPU。请切换到 CPU，或修复 NVIDIA 驱动 / CUDA / PyTorch 环境。

切换到 CPU：

```bash
python tools/train_segmentation.py --client a --device cpu
```

确认是否真的在用 GPU：查看终端或 `logs\train_segmentation.log`，应出现类似：

```text
当前训练设备: GPU(0)
GPU 名称: NVIDIA GeForce RTX 5060 Laptop GPU
```

## 输出模型

训练完成后，脚本会把 YOLOv8-seg 的 `best.pt` 复制为：

```bash
D:\workspace\crop-lodging-trainer\models\trained\clientA_crop_lodging.pt
D:\workspace\crop-lodging-trainer\models\trained\clientB_crop_lodging.pt
```

日志位置：

```bash
D:\workspace\crop-lodging-trainer\logs\prepare_seg_dataset.log
D:\workspace\crop-lodging-trainer\logs\train_segmentation.log
```
