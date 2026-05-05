# 农作物倒伏检测训练框架

一个基于联邦学习的语义分割训练框架，用于检测和分割农业图像中的农作物倒伏现象。

## 📋 项目概述

本项目实现了基于 YOLOv8 的语义分割模型，用于农作物倒伏检测。它支持联邦学习设置，包含两个客户端（A 和 B），可以在不同的数据集上独立训练，同时保持相同的数据集结构。

**主要功能：**
- 自动化基于掩码的语义分割数据准备
- YOLOv8-seg 训练集成
- 支持多客户端联邦学习配置
- GPU/CPU 训练支持
- 完整的日志记录和模型检查点

## 📂 项目结构

```
crop-lodging-trainer/
├── datasets/
│   ├── crop_lodging_raw/          # 原始图像和掩码
│   │   └── crop_lodging-1/
│   └── prepared/                   # 处理后的训练数据
│       ├── client_a/
│       │   ├── train/
│       │   │   ├── images/
│       │   │   └── masks/
│       │   └── dataset_meta.json
│       ├── client_b/
│       │   ├── train/
│       │   │   ├── images/
│       │   │   └── masks/
│       │   └── dataset_meta.json
│       └── split_report.json
├── models/
│   ├── base/                       # 基础模型（如 yolov8n-seg.pt）
│   └── trained/                    # 训练后的输出模型
├── tools/
│   ├── prepare_seg_dataset.py      # 数据准备脚本
│   ├── train_segmentation.py       # 训练脚本
│   ├── download_crop_lodging.py    # 数据下载工具
│   ├── dataset_utils.py            # 数据集工具函数
│   └── path_manager.py             # 路径配置
├── logs/                           # 训练日志
├── runs/                           # YOLOv8 训练输出
├── requirements.txt
└── README.md

```

## 🚀 快速开始

### 1. 安装

克隆仓库并安装依赖：

```bash
git clone <repository-url>
cd crop-lodging-trainer
pip install -r requirements.txt
```

### 2. 准备数据

将原始数据（图像 + 掩码）放在以下位置：
```bash
datasets/crop_lodging_raw/crop_lodging-1/
```

**预期格式：**
- 原始图像：`IMG_2490_jpeg_jpg.rf.xxx.jpg`
- 对应的掩码：`IMG_2490_jpeg_jpg.rf.xxx_mask.png`

脚本将使用 `_mask.png` 后缀自动配对图像和掩码。

### 3. 转换数据为 YOLOv8 格式

```bash
python tools/prepare_seg_dataset.py
```

此脚本将：
- 自动配对图像和掩码
- 将掩码转换为 YOLOv8-seg 多边形标注
- 将数据分割为客户端 A（100% 数据）和客户端 B（75% 数据）
- 生成包含详细统计信息的 `split_report.json`

### 4. 训练模型

**训练客户端 A：**
```bash
python tools/train_segmentation.py --client a
```

**训练客户端 B：**
```bash
python tools/train_segmentation.py --client b
```

**按顺序训练两个客户端：**
```bash
python tools/train_segmentation.py --client both
```

### 5. 输出模型

训练后的模型保存在以下位置：
- `models/trained/clientA_crop_lodging.pt`
- `models/trained/clientB_crop_lodging.pt`

## 🔧 配置

### 基础模型

本项目使用 YOLOv8 nano 进行分割。下载基础模型：

```bash
models/base/yolov8n-seg.pt
```

如果不存在，训练脚本将尝试自动下载。

### 数据规则

- **客户端 A**: 使用 100% 的成功配对样本进行训练
- **客户端 B**: 使用 75% 的成功配对样本进行训练
- **验证集**: 使用与训练数据相同的数据作为验证集（在 data.yaml 中配置）

此设置是为了联邦学习测试而设计的：
- 允许模型学习更多数据
- 由于训练样本数量不同，生成不同的模型权重
- 模拟现实的联邦学习场景

## 💻 GPU 支持

### 检查 GPU 可用性

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA 不可用')"
```

### 使用 GPU 训练

```bash
python tools/train_segmentation.py --client a --device 0
```

### 使用 CPU 训练

```bash
python tools/train_segmentation.py --client a --device cpu
```

**注意：** 如果请求 GPU 训练但 GPU 环境配置错误，脚本将抛出错误，而不是静默回退到 CPU。

### 验证 GPU 使用

查看训练输出或日志：
```bash
logs/train_segmentation.log
```

查找类似的消息：
```
当前训练设备: GPU(0)
GPU 名称: NVIDIA GeForce RTX 5060 Laptop GPU
```

## 📊 输入/输出详情

### 输入数据格式

原始数据应遵循以下结构：
```
crop_lodging_raw/
└── crop_lodging-1/
    ├── IMG_001_jpeg_jpg.rf.xxx.jpg
    ├── IMG_001_jpeg_jpg.rf.xxx_mask.png
    ├── IMG_002_jpeg_jpg.rf.xxx.jpg
    ├── IMG_002_jpeg_jpg.rf.xxx_mask.png
    └── ...
```

### 输出数据结构

运行 `prepare_seg_dataset.py` 后：
```
prepared/
├── client_a/
│   ├── train/
│   │   ├── images/
│   │   │   ├── IMG_001_jpeg_jpg.rf.xxx.jpg
│   │   │   └── ...
│   │   └── masks/
│   │       ├── IMG_001_jpeg_jpg.rf.xxx_mask.png
│   │       └── ...
│   └── dataset_meta.json
├── client_b/
│   ├── train/
│   │   ├── images/
│   │   └── masks/
│   └── dataset_meta.json
└── split_report.json
```

### 输出模型

```
models/trained/
├── clientA_crop_lodging.pt    # 客户端 A 的最佳权重
└── clientB_crop_lodging.pt    # 客户端 B 的最佳权重
```

## 📝 日志记录

所有操作都记录到 `logs/` 目录：

- `prepare_seg_dataset.log` - 数据准备日志
- `train_segmentation.log` - 训练日志

训练输出（包括检查点）保存在：
- `runs/` - YOLOv8 训练输出

## 🔧 高级用法

### 自定义训练参数

训练脚本继承 YOLOv8 的参数。常见选项：

```bash
python tools/train_segmentation.py --client a --epochs 100 --batch 32
```

### 数据下载

下载其他农作物倒伏数据集：

```bash
python tools/download_crop_lodging.py
```

## 📋 依赖项

- **ultralytics** (>=8.0.0) - YOLOv8 框架
- **opencv-python** (>=4.8.0) - 图像处理
- **numpy** (>=1.23.0) - 数值计算
- **torch** (>=2.0.0) - PyTorch 深度学习框架

## 🎯 应用场景

- **精准农业**: 检测农作物倒伏以预测产量
- **农业 AI**: 训练用于农作物健康监测的模型
- **联邦学习研究**: 测试分布式学习场景
- **计算机视觉**: 农业数据上的语义分割

## 📄 数据处理

**重要提示：** 原始原始数据不会被修改。准备脚本：
- 从 `crop_lodging_raw/` 读取（原始数据）
- 写入 `prepared/`（处理后的数据）
- 保留原始图像和掩码

数据配对是自动的，使用 `_mask.png` 文件名约定。失败的配对会通过清晰的错误消息进行记录。

## 🐛 故障排除

### GPU 未被检测

1. 使用上述命令检查 GPU 可用性
2. 验证 NVIDIA 驱动程序是否已安装
3. 确保 CUDA 与您的 PyTorch 版本兼容
4. 使用 `--device cpu` 回退到 CPU 训练

### 数据准备失败

1. 检查掩码是否遵循 `*_mask.png` 命名约定
2. 验证图像和掩码的尺寸相同
3. 查看 `logs/prepare_seg_dataset.log` 了解详细错误信息

### 训练问题

1. 检查可用的 GPU 内存：`nvidia-smi` 或 `gpustat`
2. 减小批大小：`--batch 16`
3. 查看 `logs/train_segmentation.log` 了解错误
4. 确保基础模型存在：`models/base/yolov8n-seg.pt`

## 📄 许可证

[请在此处指定您的许可证]

## 👥 贡献

欢迎贡献！请：
1. 创建特性分支
2. 进行您的更改
3. 提交拉取请求

## 📧 联系方式

[添加联系信息或项目维护者详情]

## 🔗 参考资源

- [YOLOv8 文档](https://docs.ultralytics.com/tasks/segment/)
- [联邦学习概念](https://zh.wikipedia.org/wiki/%E8%81%94%E9%82%A6%E5%AD%A6%E4%B9%A0)
- [PyTorch 文档](https://pytorch.org/docs/)
