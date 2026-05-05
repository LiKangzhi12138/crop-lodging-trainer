from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_ROOT = PROJECT_ROOT / "datasets" / "crop_lodging_raw" / "crop_lodging-1"
PREPARED_DATA_ROOT = PROJECT_ROOT / "datasets" / "prepared"
YOLO_DATA_ROOT = PROJECT_ROOT / "datasets" / "yolo_seg"

BASE_MODEL_PATH = PROJECT_ROOT / "models" / "base" / "yolov8n-seg.pt"
TRAINED_MODEL_ROOT = PROJECT_ROOT / "models" / "trained"

LOG_ROOT = PROJECT_ROOT / "logs"
PREPARE_LOG_PATH = LOG_ROOT / "prepare_seg_dataset.log"
TRAIN_LOG_PATH = LOG_ROOT / "train_segmentation.log"

RUNS_ROOT = PROJECT_ROOT / "runs" / "crop_lodging_seg"

CLIENT_B_TRAIN_RATIO = 0.75


def ensure_project_dirs() -> None:
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    TRAINED_MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)


def client_dir_name(client: str) -> str:
    client = client.lower().strip()
    if client not in {"a", "b"}:
        raise ValueError(f"未知客户端: {client}")
    return f"client_{client}"


def prepared_client_root(client: str) -> Path:
    return PREPARED_DATA_ROOT / client_dir_name(client)


def yolo_client_root(client: str) -> Path:
    return YOLO_DATA_ROOT / client_dir_name(client)


def final_model_path(client: str) -> Path:
    client = client.lower().strip()
    if client == "a":
        return TRAINED_MODEL_ROOT / "clientA_crop_lodging.pt"
    if client == "b":
        return TRAINED_MODEL_ROOT / "clientB_crop_lodging.pt"
    raise ValueError(f"未知客户端: {client}")
