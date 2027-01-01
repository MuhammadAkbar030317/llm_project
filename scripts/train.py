import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import torch

from src.checkpoint import load_checkpoint
from src.dataset_builder import DatasetBuilder
from src.model import OurLLM
from src.model_config import load_config
from src.seeds import set_seed
from src.tokenization import DataTokenizer
from src.trainer import Trainer
from src.train_config import load_train_config

TRAIN_BIN = ROOT_DIR / "dataset" / "train.bin"
VAL_BIN = ROOT_DIR / "dataset" / "val.bin"
META_FILE = ROOT_DIR / "dataset" / "meta.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT_DIR / "configs" / "run.yaml")
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args()

    model_config = load_config(args.config)
    train_config = load_train_config(args.config)
    set_seed(train_config.seed)

    meta = json.loads(META_FILE.read_text(encoding="utf-8"))
    if meta["vocab_size"] != model_config.vocab_size:
        raise ValueError(
            "config vocab_size ({}) does not match meta.json vocab_size ({})".format(
                model_config.vocab_size, meta["vocab_size"]
            )
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = OurLLM(model_config)

    data_tokenizer = DataTokenizer()
    data_tokenizer.load_tokenizer()          
    if data_tokenizer.tokenizer is None:
        return

    dataset_builder = DatasetBuilder(data_tokenizer.tokenizer, seed=train_config.seed)

    trainer = Trainer(model, dataset_builder, TRAIN_BIN, VAL_BIN,
                      model_config, train_config, device)

    start_step = 0
    best_val_loss = float("inf")
    if args.resume:
        start_step, best_val_loss = load_checkpoint(
            args.resume, model, optimizer=trainer.optimizer, map_location=device
        )
        start_step += 1
        print("Resumed at step", start_step)

    print("=== Training {:,} parameters ===".format(model.num_parameters()))

    log_path = Path(train_config.out_dir) / "train_log.jsonl"
    best_val_loss = trainer.train(
        start_step=start_step, best_val_loss=best_val_loss, log_path=log_path
    )

    print("Training finished. Best val loss: {:.4f}".format(best_val_loss))


if __name__ == "__main__":
    main()