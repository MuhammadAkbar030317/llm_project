import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.model_config import load_config

CONFIG_PATH = ROOT_DIR / "configs" / "run.yaml"
DATASET_DIR = ROOT_DIR / "dataset"
META_PATH = DATASET_DIR / "model_meta.json"

config = load_config(CONFIG_PATH)

parameters = config.estimate_parameters()

meta = {
    "model_config": config.to_dict(),
    "model_info": {
        "head_dim": config.head_dim(),
        "total_parameters": parameters["total"],
        "non_embedding_parameters": parameters["non_embedding"],
        "embedding_parameters": parameters["embedding"],
        "position_parameters": parameters["position"],
        "estimated_training_memory_mb": config.estimate_training_memory_mb()
    }
}

DATASET_DIR.mkdir(parents=True, exist_ok=True)

with open(META_PATH, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=4, ensure_ascii=False)

print("Model config loaded successfully")
print("Total parameters:", parameters["total"])
print("Meta saved to:", META_PATH)
