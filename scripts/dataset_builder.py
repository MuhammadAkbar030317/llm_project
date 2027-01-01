
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.dataset_builder import DatasetBuilder
from src.tokenization import DataTokenizer


INPUT_PATH = ROOT_DIR / "data" / "processed" / "wikitext_processed.jsonl"

TOKENIZER_PATH = ROOT_DIR / "tokenizer" / "tokenizer.json"

TRAIN_BIN = ROOT_DIR / "dataset" / "train.bin"
VAL_BIN = ROOT_DIR / "dataset" / "val.bin"
META_PATH = ROOT_DIR / "dataset" / "meta.json"


def main():

    tokenizer = DataTokenizer()
    tokenizer.load_tokenizer()
    if tokenizer.tokenizer is None:
        return
    dataset_builder = DatasetBuilder(
        tokenizer=tokenizer.tokenizer,
        val_ratio=0.01,
        seed=1337
    )

    dataset_builder.run(
        input_path=INPUT_PATH,
        train_bin=TRAIN_BIN,
        val_bin=VAL_BIN,
        meta_path=META_PATH,
        block_size=256
    )

    print("Dataset building completed!")


if __name__ == "__main__":
    main()