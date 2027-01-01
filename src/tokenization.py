
from pathlib import Path
import json
import time
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
from tqdm import tqdm


class DataTokenizer:

    def __init__(self):

        self.project_root = Path(__file__).resolve().parents[1]

        self.processed_dir = self.project_root / "data" / "processed"
        self.tokenizer_dir = self.project_root / "tokenizer"
        self.tokenized_dir = self.tokenizer_dir / "tokenized"

        self.final_file = self.processed_dir / "wikitext_processed.jsonl"
        self.tokenizer_file = self.tokenizer_dir / "tokenizer.json"
        self.tokenized_file = self.tokenized_dir / "wikitext_tokenized.jsonl"

        self.tokenizer_dir.mkdir(parents=True, exist_ok=True)
        self.tokenized_dir.mkdir(parents=True, exist_ok=True)

        self.vocab_size = 8000 ## BPE new newest best n2 ne2 new2 es 2 est 2  8000*256 
        self.min_frequency = 2
        self.special_tokens = ["<eos>"]# unk 256 

        self.tokenizer_sample_docs = 200_000
        self.batch_size = 1000

        self.tokenizer = None

    def load_jsonl(self, path, max_docs=None):

        texts = []

        with open(path, "r", encoding="utf-8") as f:

            for i, line in enumerate(f):

                if max_docs is not None and i >= max_docs:
                    break

                texts.append(json.loads(line)["text"])

        return texts

    def tokenizer_corpus_iterator(self, texts, batch_size=1000):

        for i in range(0, len(texts), batch_size):
            yield from texts[i:i + batch_size]

    def train_tokenizer(self):

        if not self.final_file.exists():
            print("Final corpus topilmadi:", self.final_file)
            return

        train_texts = self.load_jsonl(
            self.final_file,
            max_docs=self.tokenizer_sample_docs
        )

        print("Tokenizer training documents:", len(train_texts))

        self.tokenizer = Tokenizer(models.BPE())

        self.tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
            add_prefix_space=False
        )

        self.tokenizer.decoder = decoders.ByteLevel()

        trainer = trainers.BpeTrainer(
            vocab_size=self.vocab_size,
            special_tokens=self.special_tokens,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            min_frequency=self.min_frequency,
            show_progress=True
        )

        start_time = time.time()

        self.tokenizer.train_from_iterator(
            self.tokenizer_corpus_iterator(
                train_texts,
                self.batch_size
            ),
            trainer=trainer,
            length=len(train_texts)
        )

        training_time = time.time() - start_time

        print("Tokenizer training time: {:.1f} seconds".format(training_time))

        self.tokenizer.save(str(self.tokenizer_file))

        print("Tokenizer saved:", self.tokenizer_file)
        print(
            "Tokenizer size: {:.2f} MB".format(
                self.tokenizer_file.stat().st_size / 1024**2
            )
        )

        print("Actual vocab size:", self.tokenizer.get_vocab_size())

        del train_texts

    def load_tokenizer(self):

        if not self.tokenizer_file.exists():
            print("Tokenizer file topilmadi:", self.tokenizer_file)
            return

        self.tokenizer = Tokenizer.from_file(
            str(self.tokenizer_file)
        )

        print("Tokenizer loaded:", self.tokenizer_file)
        return self.tokenizer

    def inspect_vocabulary(self):

        if self.tokenizer is None:
            self.load_tokenizer()

        if self.tokenizer is None:
            return

        vocab = self.tokenizer.get_vocab()

        id_to_token = {
            i: token
            for token, i in vocab.items()
        }

        print("Actual vocab size:", self.tokenizer.get_vocab_size())

        print("First 20 tokens:")

        print([
            id_to_token[i]
            for i in range(min(20, len(id_to_token)))
        ])

        for token in self.special_tokens:

            print(
                "{} -> ID {}".format(
                    token,
                    self.tokenizer.token_to_id(token)
                )
            )

        start = 256 + len(self.special_tokens)

        print("First 40 learned tokens:")

        print([
            id_to_token[i]
            for i in range(
                start,
                min(start + 40, len(id_to_token))
            )
        ])

        longest = sorted(
            vocab.keys(),
            key=len,
            reverse=True
        )[:15]

        print("Longest 15 tokens:", longest)

    def round_trip(self, text, verbose=True):

        if self.tokenizer is None:
            self.load_tokenizer()

        if self.tokenizer is None:
            return False

        encoding = self.tokenizer.encode(text)

        decoded_text = self.tokenizer.decode(encoding.ids)

        ok = decoded_text == text

        if verbose:

            status = "OK" if ok else "XATO"

            print(
                "[{}] {:>3} token  {!r}".format(
                    status,
                    len(encoding.ids),
                    text[:60]
                )
            )

            if not ok:

                print("Kutilgan:", repr(text))
                print("Olingan :", repr(decoded_text))

        return ok

    def test_tokenizer(self):

        edge_cases = [
            "Hello, how are you?",
            "Artificial intelligence is changing the world.",
            "The quick brown fox jumps over the lazy dog.",
            "Python is a popular programming language.",
            "print('Hello World!')",
            "for i in range(10): print(i)",
            "def add(a, b): return a + b",
            "x = [1, 2, 3, 4, 5]",
            "This is a test with 12345 numbers.",
            "Special characters: !@#$%^&*()",
            "This sentence has     multiple spaces.",
            "First line\nSecond line\nThird line",
            "Emoji test: 😀 🚀 🔥",
            "Uzbekistan is a beautiful country.",
            ""
        ]

        print("--- Edge case tests ---")

        passed = 0

        for text in edge_cases:

            if self.round_trip(text):
                passed += 1

        print("{}/{} passed".format(passed, len(edge_cases)))

        if passed == len(edge_cases):
            print("All round-trip tests passed!")
        else:
            print("Some round-trip tests failed.")

    def tokenize_dataset(self):

        if self.tokenizer is None:
            self.load_tokenizer()

        if self.tokenizer is None:
            return

        if not self.final_file.exists():
            print("Final corpus topilmadi:", self.final_file)
            return

        total_docs = sum(
            1 for _ in open(self.final_file, "r", encoding="utf-8")
        )

        total_tokens = 0

        with open(self.final_file, "r", encoding="utf-8") as input_file:

            with open(self.tokenized_file, "w", encoding="utf-8") as output_file:

                for line in tqdm(
                    input_file,
                    total=total_docs,
                    desc="Tokenizing"
                ):

                    doc = json.loads(line)

                    text = doc["text"]

                    encoding = self.tokenizer.encode(text)

                    record = {
                        "input_ids": encoding.ids
                    }

                    total_tokens += len(encoding.ids)

                    output_file.write(
                        json.dumps(record) + "\n"
                    )

        print("Tokenized dataset saved:", self.tokenized_file)
        print("Documents:", total_docs)
        print("Total tokens:", total_tokens)

        print(
            "Tokenized file size: {:.2f} MB".format(
                self.tokenized_file.stat().st_size / 1024**2
            )
        )

    def run(self):

        self.train_tokenizer()

        if self.tokenizer is None:
            return

        self.inspect_vocabulary()

        self.test_tokenizer()

        self.tokenize_dataset()
