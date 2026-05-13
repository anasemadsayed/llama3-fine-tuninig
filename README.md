# 🦙 Fine-Tuning LLaMA 3 with Unsloth & LoRA

> Fine-tune **Meta's LLaMA 3 (8B)** model efficiently using **LoRA** + **4-bit quantization** — no expensive hardware required! 🚀

---

## 📖 Description

This project provides a clean, ready-to-run Jupyter Notebook for **instruction fine-tuning** of the LLaMA 3 8B language model using the [Unsloth](https://github.com/unslothai/unsloth) framework.

**The problem it solves:** Fine-tuning large language models is typically slow, memory-hungry, and expensive. This project tackles that by combining:
- **LoRA (Low-Rank Adaptation)** — trains only a small fraction of model parameters
- **4-bit quantization (QLoRA)** — dramatically cuts GPU memory usage
- **Unsloth** — makes the whole process up to **2× faster** with 30% less VRAM

Whether you want to adapt LLaMA 3 to a custom dataset or just learn how modern LLM fine-tuning works, this notebook has you covered. 🎯

---

## 📚 Table of Contents

- [Description](#-description)
- [Installation / Setup](#-installation--setup)
- [Usage](#-usage)
- [Features](#-features)
- [Tech Stack](#-tech-stack)
- [Contact / Author Info](#-contact--author-info)

---

## ⚙️ Installation / Setup

### Prerequisites

- Python `3.10+`
- A CUDA-capable GPU (Google Colab with a T4/A100 works great!)
- `pip` package manager

### Step 1 — Clone the repository

```bash
git clone https://github.com/your-username/fine-tuning-llama3.git
cd fine-tuning-llama3
```

### Step 2 — Install dependencies

```bash
pip install -r requirements.txt
```

> 💡 **Tip:** If you're on Google Colab, the notebook handles installation automatically in the first cell!

### Step 3 — Launch the notebook

```bash
jupyter notebook fine_tuning_llama3.ipynb
```

Or open it directly in [Google Colab](https://colab.research.google.com/) by uploading the `.ipynb` file.

---

## 🚀 Usage

### 1. Load the model

The notebook loads **LLaMA 3 8B** in 4-bit precision using Unsloth:

```python
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/llama-3-8b-bnb-4bit",
    max_seq_length=2048,
    load_in_4bit=True,
)
```

### 2. Attach LoRA adapters

```python
model = FastLanguageModel.get_peft_model(
    model,
    r=16,                  # LoRA rank
    lora_alpha=16,
    lora_dropout=0,
    use_gradient_checkpointing="unsloth",
)
```

### 3. Fine-tune on the Alpaca dataset

The model trains on the [`yahma/alpaca-cleaned`](https://huggingface.co/datasets/yahma/alpaca-cleaned) dataset using an instruction-following prompt format:

```
### Instruction:
Continue the fibonacci sequence.

### Input:
1, 1, 2, 3, 5, 8

### Response:
```

### 4. Run inference after training

```python
FastLanguageModel.for_inference(model)   # 2× faster inference

inputs = tokenizer([
    alpaca_prompt.format(
        "Continue the fibonacci sequence.",
        "1, 1, 2, 3, 5, 8",
        "",   # Leave blank — the model fills this in!
    )
], return_tensors="pt").to("cuda")

outputs = model.generate(**inputs, max_new_tokens=64)
print(tokenizer.batch_decode(outputs))
```

### 5. Save your fine-tuned model

```python
model.save_pretrained("anas_lora_model")

# Optional — push to Hugging Face Hub:
# model.push_to_hub("your_name/lora_model", token="...")
```

---

## ✨ Features

- 🔥 **4-bit QLoRA fine-tuning** — runs on consumer GPUs and free Colab instances
- ⚡ **Unsloth integration** — up to 2× faster training, 30% less VRAM vs vanilla HuggingFace
- 📝 **Alpaca instruction format** — plug-and-play with the widely-used instruction dataset
- 🎛️ **Configurable LoRA settings** — easily tweak rank, alpha, dropout, and target modules
- 🌊 **Streaming text generation** — watch the model generate token by token in real time
- 💾 **Local & Hub model saving** — save your LoRA adapter locally or push to Hugging Face
- 🧠 **Gradient checkpointing** — enables training on very long context lengths

---

## 🛠️ Tech Stack

| Category | Tool / Library |
|---|---|
| **Base Model** | Meta LLaMA 3 8B (`unsloth/llama-3-8b-bnb-4bit`) |
| **Fine-tuning Framework** | [Unsloth](https://github.com/unslothai/unsloth) |
| **PEFT Method** | LoRA via [PEFT](https://github.com/huggingface/peft) |
| **Trainer** | `SFTTrainer` from [TRL](https://github.com/huggingface/trl) |
| **Model Library** | [Transformers](https://github.com/huggingface/transformers) |
| **Dataset** | [yahma/alpaca-cleaned](https://huggingface.co/datasets/yahma/alpaca-cleaned) via `datasets` |
| **Quantization** | [BitsAndBytes](https://github.com/TimDettmers/bitsandbytes) (4-bit NF4) |
| **Attention** | [Flash Attention 2](https://github.com/Dao-AILab/flash-attention) / [xFormers](https://github.com/facebookresearch/xformers) |
| **Deep Learning** | [PyTorch](https://pytorch.org/) |
| **Optimizer** | AdamW 8-bit |
| **Language** | Python 3.10+ |
| **Environment** | Jupyter Notebook / Google Colab |

---

## 📬 Contact / Author Info

Made with ❤️ by **Anas**

| Platform | Link |
|---|---|
| 🐙 GitHub | [github.com/your-username](https://github.com/anasemadsayed) |
| 💼 LinkedIn | [linkedin.com/in/your-profile](https://www.linkedin.com/in/anas-emad-mousa/) |
| 📧 Email | anasemadmousa@gmail.com |

> Got questions, ideas, or want to collaborate? Feel free to open an issue or reach out! 😊

---

<div align="center">
  <sub>⭐ If you found this project helpful, consider giving it a star! It really helps.</sub>
</div>
