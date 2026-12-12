<p align="center">
  <img src="figures/banner.png" alt="Mini GPT: a decoder-only Transformer built from scratch that writes Python from English" width="100%">

<p align="center">
  <a href="https://nadda2005.github.io/mini-gpt-codegen/"><b>🌐 Project page</b></a> ·
  <a href="https://github.com/nadda2005/mini-gpt-codegen/blob/main/mini_gpt_codegen.ipynb">Notebook</a>
</p>

> **On the project page:** replay all ten generations typed out, and an interactive view of the causal attention mask.

</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.x">
  <img src="https://img.shields.io/badge/built-from%20scratch-8957E5" alt="Built from scratch">
  <img src="https://img.shields.io/badge/data-CodeSearchNet-2F81F7" alt="CodeSearchNet">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-2F5A3F" alt="MIT license"></a>
</p>

A small GPT, written from the ground up in PyTorch, that reads an English description and continues with Python code.
**No pretrained weights, no HuggingFace model classes, no Trainer**: the tokenizer, attention, Transformer blocks, training loop and sampling are all in [`mini_gpt_codegen.ipynb`](mini_gpt_codegen.ipynb).

## 🧠 How it works

```
"### Description: check if a number is even ### Code:"
        │
  Byte-level BPE tokenizer  (8,000 tokens, trained on the training set)
        │
  token embedding + learned positional embedding   (d = 256, context 256)
        │
  4 × Transformer block   ─ pre-LayerNorm
        │                  ─ 8-head causal self-attention
        │                  ─ feed-forward 256 → 1024 → 256
  LayerNorm → linear head  (weights tied with the token embedding)
        │
  sampling: temperature 0.7 · top-k 40 · top-p 0.95
        │
  "def is_even(n): ..."   until <|endoftext|>
```

| | |
|:--|:--|
| **Parameters** | 5.27 M (embedding and output layer share weights) |
| **Data** | [CodeSearchNet](https://huggingface.co/datasets/code_search_net), Python: docstring → whole function. After cleaning (no empty or very short docstrings, no functions over 1,000 characters, no duplicates): 270 K training pairs, of which 50 K are used, plus 5 K validation and 5 K test |
| **Objective** | Next-token prediction on `### Description: … ### Code: … <|endoftext|>` |
| **Training** | 25 epochs, AdamW (lr 3e-4, β = 0.9 / 0.95, weight decay 0.01), 500 warm-up steps then cosine decay, gradient clipping 1.0, mixed precision. 42.6 minutes on a Quadro RTX 4000 |

## 📊 Results

<p align="center">
  <img src="figures/training_curves.png" alt="Training and validation loss, and validation perplexity, over 25 epochs" width="100%">
</p>

| | Epoch 1 | Epoch 25 |
|:--|:-:|:-:|
| Train loss | 4.458 | **1.862** |
| Validation loss | 3.653 | **2.180** |
| Validation perplexity | 38.6 | **8.85** |

Validation loss was still going down at epoch 25, so the model had not converged.

### What it generates

The model has clearly learned the **shape** of Python: signatures, docstrings that repeat the request, indentation, `if / else`, loops, `return`. It has not learned to do the task. Two real outputs (temperature 0.7):

```python
# "count occurrences of a word in a string"
    count = 0
    for i in range(0, len(self._word)):
        count += 1
    return count
```

```python
# "convert celsius to fahrenheit"
    """convert celsius to fahrenheit"""
    celsius = celsius.celsius(celsius, celsius)
    celsius = celsius.celsius.celsius(celsius)
```

All ten examples are at the end of the notebook. This is about what a 5 M-parameter model trained for 40 minutes can do. It is a from-scratch learning project, not a usable code assistant.

## ⚠️ Known issues

- **The first characters of each output are cut off.** `tokenizer.decode()` drops special tokens by default, so the `### Code:` marker disappears from the decoded text. `generate_code()` then falls back to `full_text[len(prompt):]`, which removes about 25 characters too many (the length of the missing special tokens). That is why every example starts in the middle of a word, like `function):` or `alue):`. The fix is one line: `tokenizer.decode(generated_ids, skip_special_tokens=False)`.
- **Most functions look like methods (`self`).** CodeSearchNet is mined from real repositories, where most documented functions are class methods. The model copies that style even for simple requests.
- **No BLEU score yet.** BLEU is imported but never computed. The notebook reports only loss and perplexity.

## ▶️ Run it

```bash
pip install -r requirements.txt
jupyter notebook mini_gpt_codegen.ipynb
```

The dataset downloads automatically from HuggingFace. A GPU is strongly recommended. The notebook writes its files (tokenizer, checkpoint, plots) to `/kaggle/working/`: change `CONFIG["tokenizer_path"]`, `CONFIG["model_save_path"]` and `train_file_path` to run elsewhere.

## 📄 License

[MIT](LICENSE). CodeSearchNet is distributed under its own terms.
