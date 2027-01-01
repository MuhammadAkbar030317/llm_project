# WikiText-103 Language Model

A small language modeling project built using the WikiText-103 dataset. The project focuses on preparing text data, training a Byte Pair Encoding (BPE) tokenizer, and converting text into token IDs for language model training.
This project is developed on a Windows laptop with 6 GB of GPU VRAM and 16 GB of system RAM.

## Project Goals

- Load the raw WikiText-103 dataset from Hugging Face.
- Prepare and clean Wikipedia article text.
- Train a custom BPE tokenizer.
- Convert text into token IDs.
- Save tokenized data in binary format for efficient training.
- Build and train a small language model in future development.

## Dataset

This project uses the **WikiText-103 Raw** dataset.

- Dataset: [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext)
- Configuration: `wikitext-103-raw-v1`
- Source: Wikipedia articles
- Dataset paper: *Pointer Sentinel Mixture Models*
- Paper: https://arxiv.org/abs/1609.07843

WikiText-103 contains text extracted from verified Wikipedia articles and is designed for language modeling research.

The raw version preserves the original text formatting and is suitable for text processing and tokenizer training.

## Data Pipeline

The data preparation pipeline consists of the following steps:

1. **Load** — Download WikiText-103 Raw from Hugging Face.
2. **Group** — Group lines belonging to the same Wikipedia article into one document.
3. **Detokenize** — Restore readable text from the dataset's tokenized representation where necessary.
4. **Clean** — Normalize line endings, remove control characters, and collapse excessive blank lines using `clean_text`.
5. **Filter** — Apply optional lightweight filtering. WikiText-103 is already curated, so aggressive web-data filtering is not required.
6. **Train Tokenizer** — Train a custom Byte Pair Encoding (BPE) tokenizer.
7. **Tokenize** — Convert documents into token IDs.
8. **Save** — Store tokenized data as binary arrays in `data/processed/` for efficient loading.

## Tokenizer

The project uses a custom BPE tokenizer trained on WikiText-103.

Planned tokenizer configuration:

| Setting | Value |
|---|---|
| Algorithm | Byte Pair Encoding (BPE) |
| Vocabulary size | 16,000–32,000 |
| Special token | `<eos>` |
| Tokenizer format | `tokenizer.json` |

The tokenizer configuration is saved in:

```text
tokenizer/tokenizer.json
```

This file contains the tokenizer model, vocabulary, pre-tokenizer, decoder, and related configuration.

## Installation

Create and activate a Python environment:

```bash
conda create -n torch_env python=3.10
conda activate torch_env
```

Install a PyTorch build compatible with your CUDA setup.

Use the official PyTorch installation selector to choose the correct command for your operating system, package manager, Python version, and CUDA version:

https://pytorch.org/get-started/locally/

Install the project dependencies:

```bash
pip install datasets tokenizers tqdm numpy
```

## Usage

Run the data preparation scripts from the project root.

```bash
python scripts/data_download.py
python scripts/cleaning.py
python scripts/filtering.py
python scripts/tokenization.py
```

The scripts download, clean, filter, and prepare the dataset for tokenizer training.

## Hardware

Development hardware:

| Component | Specification |
|---|---|
| GPU | NVIDIA RTX 4050 Laptop GPU |
| VRAM | 6 GB |
| RAM | 16 GB |
| Operating System | Windows |

The project is designed to use memory-efficient data processing and a small model suitable for limited hardware.

## License

### Dataset License

WikiText-103 is distributed under the licenses listed on the Hugging Face dataset page:

- [Creative Commons Attribution-ShareAlike 3.0 (CC BY-SA 3.0)](https://creativecommons.org/licenses/by-sa/3.0/)
- [GNU Free Documentation License (GFDL)](https://www.gnu.org/licenses/fdl-1.3.html)

The dataset license is separate from the license for this project's source code.

#### What CC BY-SA 3.0 Allows

You may:

- Copy and redistribute the dataset.
- Modify, transform, and build upon the dataset.
- Use the dataset for commercial or non-commercial purposes.

#### Requirements and Restrictions

When using or redistributing material under CC BY-SA 3.0, you must:

- Give appropriate credit to the original source.
- Include a link to the license.
- Indicate whether changes were made.
- Apply the ShareAlike requirement when distributing adaptations of the licensed material.
- Avoid implying that the original authors endorse your project.
- Avoid adding legal or technological restrictions that prevent others from exercising the rights granted by the license.

The dataset's GFDL terms may also apply. Review the original dataset licensing information before redistributing the dataset or modified copies.

### Project Code License

The project source code is intended to be licensed under the MIT License.

See the `LICENSE` file for the terms that apply to the project code.

The MIT License for the code does not replace or override the licenses of WikiText-103 or other third-party materials.

### Model Weights

The license for trained model weights has not yet been finalized.

If model weights are released, their licensing terms and the relationship to the training dataset will be documented separately.

## Attribution

If you use or share this project, please cite the WikiText dataset and its original paper.

Dataset:

> WikiText dataset by Salesforce AI Research.

Original paper:

> Stephen Merity, Caiming Xiong, James Bradbury, and Richard Socher.  
> *Pointer Sentinel Mixture Models*. 2016.

BibTeX:

```bibtex
@misc{merity2016pointer,
  title        = {Pointer Sentinel Mixture Models},
  author       = {Merity, Stephen and Xiong, Caiming and Bradbury, James and Socher, Richard},
  year         = {2016},
  eprint       = {1609.07843},
  archivePrefix = {arXiv}
}
```

## Project Status

This project is under active development.

The data pipeline and tokenizer are being prepared first. Model architecture and training configuration will be added in a later stage.
