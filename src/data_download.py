
from pathlib import Path
import json
from datasets import load_dataset


class DataDownload:

    def __init__(self):
        self.project_root = Path(__file__).resolve().parents[1]
        self.raw_dir = self.project_root / "data" / "raw"
        self.raw_dir.mkdir(parents=True, exist_ok=True)

        self.dataset_name = "Salesforce/wikitext"
        self.dataset_config = "wikitext-103-raw-v1"
        self.split = "train"

        self.raw_file = self.raw_dir / "wikitext_train.jsonl"

    def download(self):

        dataset = load_dataset(
            self.dataset_name,
            self.dataset_config,
            split=self.split
        )

        print(dataset)
        print(dataset[0])
        print(dataset.column_names)

        with open(self.raw_file, "w", encoding="utf-8") as f:

            for item in dataset:

                record = {
                    "text": item["text"]
                }

                f.write(
                    json.dumps(record, ensure_ascii=False) + "\n"
                )

        print(f"Saved raw data to: {self.raw_file}")
        print(
            f"File size: "
            f"{self.raw_file.stat().st_size / (1024**2):.2f} MB"
        )
