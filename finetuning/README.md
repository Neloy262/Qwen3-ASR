## Fine-tuning Qwen3-ASR

This script fine-tunes **Qwen3-ASR** using JSONL audio-text pairs. It supports multi-GPU training via `torchrun`.

### 1) Setup

First, install the training, ASR evaluation, PEFT, and Comet packages:

```bash
pip install -U qwen-asr datasets evaluate jiwer peft comet_ml
```

If you install this repository from source, you can also use the finetuning
extra:

```bash
pip install -e ".[finetune]"
```

Then, to reduce GPU memory usage and speed up training, it is recommended to install FlashAttention 2.

```bash
pip install -U flash-attn --no-build-isolation
```

If your machine has less than 96GB of RAM and lots of CPU cores, run:

```bash
MAX_JOBS=4 pip install -U flash-attn --no-build-isolation
```

Also, you should have hardware that is compatible with FlashAttention 2. Read more about it in the official documentation of the [FlashAttention repository](https://github.com/Dao-AILab/flash-attention). FlashAttention 2 can only be used when a model is loaded in `torch.float16` or `torch.bfloat16`.

### 2) Input JSONL format

Prepare your training file as JSONL (one JSON per line). Each line must contain:

- `audio`: path to a WAV file
- `text`: transcript text (you can include a language prefix)

Example:
```jsonl
{"audio":"/data/wavs/utt0001.wav","text":"language English<asr_text>This is a test sentence."}
{"audio":"/data/wavs/utt0002.wav","text":"language English<asr_text>Another example."}
{"audio":"/data/wavs/utt0003.wav","text":"language English<asr_text>Fine-tuning data line."}
```

Language prefix recommendation:

- If you **have** language info, use:
  - `language English<asr_text>...`
  - `language Chinese<asr_text>...`
- If you **do not have** language info, use:
  - `language None<asr_text>...`

Note:
- If you set `language None`, the model will not learn language detection from that prefix.

### 3) Fine-tune (single GPU)

```bash
python qwen3_asr_sft.py \
  --model_path Qwen/Qwen3-ASR-1.7B \
  --train_file ./train.jsonl \
  --eval_file ./eval.jsonl \
  --output_dir ./qwen3-asr-finetuning-out \
  --batch_size 32 \
  --grad_acc 4 \
  --lr 2e-5 \
  --epochs 1 \
  --save_steps 200 \
  --save_total_limit 5 \
  --eval_batch_size 8 \
  --eval_max_new_tokens 512 \
  --eval_metric_sample_size 50
```

Checkpoints will be written to:
- `./qwen3-asr-finetuning-out/checkpoint-<global_step>`

### 4) Fine-tune with PEFT LoRA

Pass `--use_peft 1` to train text-decoder LoRA adapters while keeping the base
model frozen:

```bash
python qwen3_asr_sft.py \
  --model_path Qwen/Qwen3-ASR-1.7B \
  --train_file ./train.jsonl \
  --eval_file ./eval.jsonl \
  --output_dir ./qwen3-asr-lora-out \
  --use_peft 1 \
  --lora_r 16 \
  --lora_alpha 32 \
  --lora_dropout 0.05 \
  --batch_size 32 \
  --grad_acc 4 \
  --lr 1e-4 \
  --epochs 1 \
  --save_steps 200
```

PEFT checkpoints are adapter-only and will contain files such as
`adapter_config.json` and adapter weights. Load them with the base model as
shown in the inference section below.

### 5) Fine-tune (multi GPU with torchrun)

```bash
export CUDA_VISIBLE_DEVICES=0,1
torchrun --nproc_per_node=2 qwen3_asr_sft.py \
  --model_path Qwen/Qwen3-ASR-1.7B \
  --train_file ./train.jsonl \
  --output_dir ./qwen3-asr-finetuning-out \
  --batch_size 32 \
  --grad_acc 4 \
  --lr 2e-5 \
  --epochs 1 \
  --save_steps 200
```

### 6) Resume training

Option A: explicitly set a checkpoint path:

```bash
python qwen3_asr_sft.py \
  --train_file ./train.jsonl \
  --output_dir ./qwen3-asr-finetuning-out \
  --resume_from ./qwen3-asr-finetuning-out/checkpoint-200
```

Option B: automatically resume from the latest checkpoint under `output_dir`:

```bash
python qwen3_asr_sft.py \
  --train_file ./train.jsonl \
  --output_dir ./qwen3-asr-finetuning-out \
  --resume 1
```

### 7) Quick inference test

For full fine-tuning checkpoints, load the checkpoint directly:

```python
import torch
from qwen_asr import Qwen3ASRModel

model = Qwen3ASRModel.from_pretrained(
    "qwen3-asr-finetuning-out/checkpoint-200",
    dtype=torch.bfloat16,
    device_map="cuda:0",
)

results = model.transcribe(
    audio="https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-ASR-Repo/asr_en.wav",
)

print(results[0].language)
print(results[0].text)
```

For PEFT LoRA checkpoints, load the base model first and then attach the
adapter:

```python
import torch
from peft import PeftModel
from qwen_asr import Qwen3ASRModel

model = Qwen3ASRModel.from_pretrained(
    "Qwen/Qwen3-ASR-1.7B",
    dtype=torch.bfloat16,
    device_map="cuda:0",
)
model.model = PeftModel.from_pretrained(
    model.model,
    "qwen3-asr-lora-out/checkpoint-200",
)

results = model.transcribe(
    audio="https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-ASR-Repo/asr_en.wav",
)

print(results[0].language)
print(results[0].text)
```

### 8) WER/CER evaluation and Comet ML

When `--eval_file` is provided, validation reports normalized word error rate
(`eval_wer`) and character error rate (`eval_cer`) as percentages. By default,
periodic validation computes generated WER/CER on a fresh random sample of up to
50 validation examples to keep checkpoint evaluation fast. Generated WER/CER is
never computed on the full validation set. Validation loss still runs on the
full validation set.

The script lowercases and removes punctuation before scoring, following the
Hugging Face
[ASR evaluation guide](https://huggingface.co/learn/audio-course/en/chapter5/evaluation).
Lower values are better, and WER can exceed 100%.

Generated WER/CER evaluation is intended for the single-process training command.

To report the training and evaluation metrics to Comet, configure the Comet SDK
and pass `--report_to comet_ml`:

```bash
export COMET_API_KEY="your-api-key"
export COMET_PROJECT_NAME="qwen3-asr-finetuning"
# Optional: export COMET_WORKSPACE="your-workspace"

python qwen3_asr_sft.py \
  --train_file ./train.jsonl \
  --eval_file ./eval.jsonl \
  --output_dir ./qwen3-asr-finetuning-out \
  --eval_batch_size 8 \
  --eval_max_new_tokens 512 \
  --eval_metric_sample_size 50 \
  --report_to comet_ml
```

The evaluation batch size controls transcript generation and can be reduced if
evaluation runs out of GPU memory. The random metric subset sequence is seeded
with `--eval_metric_seed 42` by default.

### One-click shell script example

```bash
#!/usr/bin/env bash
set -e

export CUDA_VISIBLE_DEVICES=0,1

MODEL_PATH="Qwen/Qwen3-ASR-1.7B"
TRAIN_FILE="./train.jsonl"
EVAL_FILE="./eval.jsonl"
OUTPUT_DIR="./qwen3-asr-finetuning-out"

torchrun --nproc_per_node=2 qwen3_asr_sft.py \
  --model_path ${MODEL_PATH} \
  --train_file ${TRAIN_FILE} \
  --eval_file ${EVAL_FILE} \
  --output_dir ${OUTPUT_DIR} \
  --batch_size 32 \
  --grad_acc 4 \
  --lr 2e-5 \
  --epochs 1 \
  --log_steps 10 \
  --save_strategy steps \
  --save_steps 200 \
  --save_total_limit 5 \
  --num_workers 2 \
  --pin_memory 1 \
  --persistent_workers 1 \
  --prefetch_factor 2
```
