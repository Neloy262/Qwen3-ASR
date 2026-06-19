# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import argparse
import os
import random
import re
import shutil
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import evaluate
import librosa
import torch
from datasets import load_dataset
from qwen_asr import Qwen3ASRModel
from transformers import GenerationConfig, Trainer, TrainerCallback, TrainingArguments
from transformers.models.whisper.english_normalizer import BasicTextNormalizer


TEXT_LORA_MODULE_SUFFIXES = {
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
}


def patch_outer_forward(model):
    cls = model.__class__
    if getattr(cls, "_forward_patched", False):
        return

    if not hasattr(model, "thinker") or not hasattr(model.thinker, "forward"):
        raise RuntimeError(
            "Cannot patch forward: model has no `.thinker.forward`. "
            "Your qwen3_asr model may be incompatible."
        )

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        input_features=None,
        feature_attention_mask=None,
        labels=None,
        **kwargs,
    ):
        return self.thinker.forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            input_features=input_features,
            feature_attention_mask=feature_attention_mask,
            labels=labels,
            **kwargs,
        )

    cls.forward = forward
    cls._forward_patched = True


_CKPT_RE = re.compile(r"^checkpoint-(\d+)$")


def find_latest_checkpoint(output_dir: str) -> Optional[str]:
    if not output_dir or not os.path.isdir(output_dir):
        return None
    best_step = None
    best_path = None
    for name in os.listdir(output_dir):
        m = _CKPT_RE.match(name)
        if not m:
            continue
        step = int(m.group(1))
        path = os.path.join(output_dir, name)
        if os.path.isdir(path) and (best_step is None or step > best_step):
            best_step = step
            best_path = path
    return best_path


def load_audio(path: str, sr: int = 16000):
    wav, _ = librosa.load(path, sr=sr, mono=True)
    return wav


def build_prefix_messages(prompt: str, audio_array):
    return [
        {"role": "system", "content": prompt or ""},
        {"role": "user", "content": [{"type": "audio", "audio": audio_array}]},
    ]


def make_preprocess_fn_prefix_only(processor):
    def _preprocess(ex: Dict[str, Any]) -> Dict[str, Any]:
        prompt = ex.get("prompt", "")
        dummy_audio = None
        prefix_msgs = build_prefix_messages(prompt, dummy_audio)
        prefix_text = processor.apply_chat_template(
            [prefix_msgs], add_generation_prompt=True, tokenize=False
        )[0]
        return {
            "prompt": prompt,
            "audio": ex["audio"],
            "target": ex["text"],
            "prefix_text": prefix_text,
        }

    return _preprocess


@dataclass
class DataCollatorForQwen3ASRFinetuning:
    processor: Any
    sampling_rate: int = 16000

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        audio_paths = [f["audio"] for f in features]
        prefix_texts = [f["prefix_text"] for f in features]
        targets = [f["target"] for f in features]

        eos = self.processor.tokenizer.eos_token or ""
        full_texts = [pfx + tgt + eos for pfx, tgt in zip(prefix_texts, targets)]
        audios = [load_audio(p, sr=self.sampling_rate) for p in audio_paths]

        full_inputs = self.processor(
            text=full_texts,
            audio=audios,
            return_tensors="pt",
            padding=True,
            truncation=False,
        )
        prefix_inputs = self.processor(
            text=prefix_texts,
            audio=audios,
            return_tensors="pt",
            padding=True,
            truncation=False,
        )

        prefix_lens = prefix_inputs["attention_mask"].sum(dim=1).tolist()
        labels = full_inputs["input_ids"].clone()
        for i, pl in enumerate(prefix_lens):
            labels[i, :pl] = -100

        pad_id = self.processor.tokenizer.pad_token_id
        if pad_id is not None:
            labels[labels == pad_id] = -100

        full_inputs["labels"] = labels
        return full_inputs


class CastFloatInputsTrainer(Trainer):
    def _prepare_inputs(self, inputs):
        inputs = super()._prepare_inputs(inputs)
        model_dtype = getattr(self.model, "dtype", None)
        if model_dtype is not None:
            for k, v in list(inputs.items()):
                if torch.is_tensor(v) and v.is_floating_point():
                    inputs[k] = v.to(dtype=model_dtype)
        return inputs


def find_text_lora_target_modules(model) -> List[str]:
    targets = []
    for name, module in model.named_modules():
        if not name.startswith("thinker.model.layers."):
            continue
        suffix = name.rsplit(".", 1)[-1]
        if suffix in TEXT_LORA_MODULE_SUFFIXES and isinstance(module, torch.nn.Linear):
            targets.append(name)
    return sorted(targets)


def apply_text_lora(model, args_cli, process_index: int):
    try:
        from peft import LoraConfig, TaskType, get_peft_model
    except ImportError as exc:
        raise ImportError(
            "PEFT fine-tuning requires the `peft` package. Install it with "
            "`pip install -U peft` or the project's finetuning extra."
        ) from exc

    target_modules = find_text_lora_target_modules(model)
    if not target_modules:
        raise RuntimeError(
            "No text LoRA target modules found under `thinker.model.layers.*`. "
            "Expected decoder Linear modules named one of: "
            f"{', '.join(sorted(TEXT_LORA_MODULE_SUFFIXES))}."
        )

    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args_cli.lora_r,
        lora_alpha=args_cli.lora_alpha,
        lora_dropout=args_cli.lora_dropout,
        bias=args_cli.lora_bias,
        target_modules=target_modules,
    )
    model = get_peft_model(model, peft_config)
    if process_index == 0:
        print(f"[peft] enabled text LoRA on {len(target_modules)} modules")
        model.print_trainable_parameters()
    return model


def extract_asr_text(target: str) -> str:
    marker = "<asr_text>"
    return target.split(marker, 1)[1] if marker in target else target


class ASRMetricTrainer(CastFloatInputsTrainer):
    def __init__(
        self,
        *args,
        asr_wrapper: Qwen3ASRModel,
        generation_batch_size: int,
        eval_max_new_tokens: int,
        eval_metric_sample_size: int,
        eval_metric_seed: int,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.asr_wrapper = asr_wrapper
        self.generation_batch_size = generation_batch_size
        self.asr_wrapper.max_inference_batch_size = generation_batch_size
        self.asr_wrapper.max_new_tokens = eval_max_new_tokens
        self.eval_metric_sample_size = eval_metric_sample_size
        self.eval_metric_seed = eval_metric_seed
        self.eval_metric_rng = random.Random(eval_metric_seed)
        self.normalizer = BasicTextNormalizer()
        self.wer_metric = None
        self.cer_metric = None
        self.last_asr_metric_step = None

    def _select_asr_metric_dataset(self, dataset):
        if len(dataset) <= 1:
            print(
                "[eval] WER/CER skipped because validation has too few rows "
                "to sample without using the full set."
            )
            return None

        sample_size = min(self.eval_metric_sample_size, len(dataset) - 1)
        indices = sorted(self.eval_metric_rng.sample(range(len(dataset)), sample_size))
        return dataset.select(indices)

    def _compute_asr_metrics(self, dataset, metric_key_prefix: str):
        predictions = []
        references = []
        was_training = self.model.training

        try:
            self.model.eval()
            for start in range(0, len(dataset), self.generation_batch_size):
                batch = dataset[start : start + self.generation_batch_size]
                results = self.asr_wrapper.transcribe(
                    audio=batch["audio"],
                    context=[prompt or "" for prompt in batch["prompt"]],
                )
                predictions.extend(result.text for result in results)
                references.extend(
                    extract_asr_text(target) for target in batch["target"]
                )
        finally:
            if was_training:
                self.model.train()

        normalized_pairs = [
            (self.normalizer(prediction).strip(), self.normalizer(reference).strip())
            for prediction, reference in zip(predictions, references)
        ]
        normalized_pairs = [pair for pair in normalized_pairs if pair[1]]
        if not normalized_pairs:
            print(
                "[eval] WER/CER skipped because all references are empty after "
                "normalization."
            )
            return {}

        normalized_predictions, normalized_references = zip(*normalized_pairs)
        if self.wer_metric is None:
            self.wer_metric = evaluate.load("wer")
        if self.cer_metric is None:
            self.cer_metric = evaluate.load("cer")

        return {
            f"{metric_key_prefix}_wer": 100.0
            * self.wer_metric.compute(
                predictions=list(normalized_predictions),
                references=list(normalized_references),
            ),
            f"{metric_key_prefix}_cer": 100.0
            * self.cer_metric.compute(
                predictions=list(normalized_predictions),
                references=list(normalized_references),
            ),
        }

    def evaluate(
        self,
        eval_dataset=None,
        ignore_keys=None,
        metric_key_prefix: str = "eval",
    ):
        metrics = super().evaluate(
            eval_dataset=eval_dataset,
            ignore_keys=ignore_keys,
            metric_key_prefix=metric_key_prefix,
        )
        dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
        if dataset is None:
            return metrics

        dataset = self._select_asr_metric_dataset(dataset)
        if dataset is None:
            self.last_asr_metric_step = self.state.global_step
            return metrics

        asr_metrics = self._compute_asr_metrics(dataset, metric_key_prefix)
        metrics.update(asr_metrics)
        if asr_metrics:
            self.log(asr_metrics)
        self.last_asr_metric_step = self.state.global_step
        return metrics


def copy_required_hf_files_for_qwen_asr(src_dir: str, dst_dir: str):
    os.makedirs(dst_dir, exist_ok=True)
    required = [
        "config.json",
        "generation_config.json",
        "preprocessor_config.json",
        "processor_config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "special_tokens_map.json",
        "chat_template.json",
        "merges.txt",
        "vocab.json",
    ]
    for fn in required:
        src = os.path.join(src_dir, fn)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(dst_dir, fn))


class MakeEveryCheckpointInferableCallback(TrainerCallback):
    def __init__(self, base_model_path: str):
        self.base_model_path = base_model_path

    def on_save(self, args: TrainingArguments, state, control, **kwargs):
        if args.process_index != 0:
            return control

        ckpt_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        if not os.path.isdir(ckpt_dir):
            ckpt_dir = kwargs.get("checkpoint", ckpt_dir)

        copy_required_hf_files_for_qwen_asr(self.base_model_path, ckpt_dir)
        return control


def parse_args():
    p = argparse.ArgumentParser("Qwen3-ASR Finetuning")

    # Paths
    p.add_argument("--model_path", type=str, default="Qwen/Qwen3-ASR-1.7B")
    p.add_argument("--train_file", type=str, default="train.jsonl")
    p.add_argument("--eval_file", type=str, default="val.jsonl")
    p.add_argument("--output_dir", type=str, default="./qwen3-asr-finetuning-out")

    # Audio
    p.add_argument("--sr", type=int, default=16000)

    # Train hyper-params
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--grad_acc", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--epochs", type=float, default=1)
    p.add_argument("--log_steps", type=int, default=10)
    p.add_argument("--lr_scheduler_type", type=str, default="linear")
    p.add_argument("--warmup_ratio", type=float, default=0.02)

    # PEFT / LoRA
    p.add_argument("--use_peft", type=int, default=1)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--lora_bias", type=str, default="none")

    # Evaluation
    p.add_argument("--eval_batch_size", type=int, default=8)
    p.add_argument("--eval_max_new_tokens", type=int, default=512)
    p.add_argument(
        "--eval_metric_sample_size",
        type=int,
        default=50,
        help=(
            "Maximum validation examples to transcribe for each periodic "
            "WER/CER calculation."
        ),
    )
    p.add_argument(
        "--eval_metric_seed",
        type=int,
        default=42,
        help="Seed used to choose the periodic WER/CER validation subset.",
    )

    # DataLoader
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--pin_memory", type=int, default=1)
    p.add_argument("--persistent_workers", type=int, default=1)
    p.add_argument("--prefetch_factor", type=int, default=2)

    # Save
    p.add_argument("--save_strategy", type=str, default="steps")
    p.add_argument("--save_steps", type=int, default=200)
    p.add_argument("--save_total_limit", type=int, default=5)

    # Resume
    p.add_argument("--resume_from", type=str, default="")
    p.add_argument("--resume", type=int, default=0)
    p.add_argument("--report_to", type=str, default="none")
    return p.parse_args()


def main():
    args_cli = parse_args()

    if args_cli.eval_batch_size <= 0:
        raise ValueError("--eval_batch_size must be greater than zero")
    if args_cli.eval_max_new_tokens <= 0:
        raise ValueError("--eval_max_new_tokens must be greater than zero")
    if args_cli.eval_metric_sample_size <= 0:
        raise ValueError("--eval_metric_sample_size must be greater than zero")
    if args_cli.use_peft not in (0, 1):
        raise ValueError("--use_peft must be 0 or 1")
    if args_cli.lora_r <= 0:
        raise ValueError("--lora_r must be greater than zero")
    if args_cli.lora_alpha <= 0:
        raise ValueError("--lora_alpha must be greater than zero")
    if not 0 <= args_cli.lora_dropout < 1:
        raise ValueError("--lora_dropout must be in [0, 1)")
    if args_cli.lora_bias not in ("none", "all", "lora_only"):
        raise ValueError("--lora_bias must be one of: none, all, lora_only")

    if not args_cli.train_file:
        raise ValueError(
            "TRAIN_FILE is required (json/jsonl). Needs fields: audio, text, optional prompt"
        )

    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    asr_wrapper = Qwen3ASRModel.from_pretrained(
        args_cli.model_path,
        dtype=torch.bfloat16 if use_bf16 else torch.float16,
        device_map=None,
    )
    model = asr_wrapper.model
    processor = asr_wrapper.processor

    patch_outer_forward(model)
    model.generation_config = GenerationConfig.from_model_config(model.config)

    raw_ds = load_dataset(
        "json",
        data_files={
            "train": args_cli.train_file,
            **({"validation": args_cli.eval_file} if args_cli.eval_file else {}),
        },
    )
    ds = raw_ds.map(make_preprocess_fn_prefix_only(processor), num_proc=1)

    keep = {"prompt", "audio", "target", "prefix_text"}
    for split in ds.keys():
        drop = [c for c in ds[split].column_names if c not in keep]
        if drop:
            ds[split] = ds[split].remove_columns(drop)

    collator = DataCollatorForQwen3ASRFinetuning(
        processor=processor, sampling_rate=args_cli.sr
    )

    training_args = TrainingArguments(
        output_dir=args_cli.output_dir,
        per_device_train_batch_size=args_cli.batch_size,
        per_device_eval_batch_size=args_cli.eval_batch_size,
        gradient_accumulation_steps=args_cli.grad_acc,
        learning_rate=args_cli.lr,
        num_train_epochs=args_cli.epochs,
        logging_steps=args_cli.log_steps,
        lr_scheduler_type=args_cli.lr_scheduler_type,
        warmup_ratio=args_cli.warmup_ratio,
        dataloader_num_workers=args_cli.num_workers,
        dataloader_pin_memory=(args_cli.pin_memory == 1),
        dataloader_persistent_workers=(args_cli.persistent_workers == 1),
        dataloader_prefetch_factor=args_cli.prefetch_factor
        if args_cli.num_workers > 0
        else None,
        save_strategy=args_cli.save_strategy,
        save_steps=args_cli.save_steps,
        save_total_limit=args_cli.save_total_limit,
        save_safetensors=True,
        eval_strategy="steps",
        eval_steps=args_cli.save_steps,
        do_eval=bool(args_cli.eval_file),
        bf16=use_bf16,
        fp16=not use_bf16,
        ddp_find_unused_parameters=False,
        remove_unused_columns=False,
        report_to=args_cli.report_to,
    )

    if args_cli.use_peft == 1:
        model = apply_text_lora(model, args_cli, training_args.process_index)
        asr_wrapper.model = model

    callbacks = []
    if args_cli.use_peft == 0:
        callbacks.append(
            MakeEveryCheckpointInferableCallback(base_model_path=args_cli.model_path)
        )

    trainer = ASRMetricTrainer(
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds.get("validation", None),
        data_collator=collator,
        tokenizer=processor.tokenizer,
        callbacks=callbacks,
        asr_wrapper=asr_wrapper,
        generation_batch_size=args_cli.eval_batch_size,
        eval_max_new_tokens=args_cli.eval_max_new_tokens,
        eval_metric_sample_size=args_cli.eval_metric_sample_size,
        eval_metric_seed=args_cli.eval_metric_seed,
    )

    resume_from = (args_cli.resume_from or "").strip()
    if not resume_from and args_cli.resume == 1:
        resume_from = find_latest_checkpoint(training_args.output_dir) or ""

    if resume_from:
        if trainer.args.process_index == 0:
            print(f"[resume] resume_from_checkpoint = {resume_from}")
        trainer.train(resume_from_checkpoint=resume_from)
    else:
        trainer.train()

    if args_cli.eval_file:
        if trainer.last_asr_metric_step != trainer.state.global_step:
            trainer.evaluate()


if __name__ == "__main__":
    main()
