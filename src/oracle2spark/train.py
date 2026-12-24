"""LoRA fine-tuning on the checked pairs. Fits on one 16 GB card."""

from __future__ import annotations

import json
import time
from pathlib import Path

from .databases import ALL
from .translate import prompt


def examples(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return [
        {"prompt": prompt(r["oracle"], ALL[r["db"]]), "completion": [{"role": "assistant", "content": r["spark"]}]}
        for r in rows
    ]


def train(
    base: str,
    data: Path,
    out: Path,
    epochs: float = 2,
    rank: int = 16,
    lr: float = 2e-4,
    batch: int = 8,
    accumulate: int = 2,
    four_bit: bool = False,
    seed: int = 0,
    limit: int | None = None,
) -> dict:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    quant = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        if four_bit
        else None
    )
    model = AutoModelForCausalLM.from_pretrained(
        base, dtype=torch.bfloat16, device_map={"": 0}, quantization_config=quant
    )
    pairs = examples(data / "train.jsonl")[:limit]
    trainer = SFTTrainer(
        model=model,
        processing_class=AutoTokenizer.from_pretrained(base),
        train_dataset=Dataset.from_list(pairs),
        eval_dataset=Dataset.from_list(examples(data / "dev.jsonl")),
        peft_config=LoraConfig(
            r=rank, lora_alpha=2 * rank, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM"
        ),
        args=SFTConfig(
            output_dir=str(out / "checkpoints"),
            num_train_epochs=epochs,
            learning_rate=lr,
            per_device_train_batch_size=batch,
            gradient_accumulation_steps=accumulate,
            per_device_eval_batch_size=batch,
            lr_scheduler_type="cosine",
            warmup_steps=50,
            max_length=1536,
            bf16=True,
            optim="adamw_torch_fused",
            gradient_checkpointing=True,
            logging_steps=20,
            eval_strategy="steps",
            eval_steps=200,
            save_strategy="no",
            report_to="none",
            seed=seed,
        ),
    )
    start = time.time()
    trainer.train()
    trainer.save_model(str(out))
    record = {
        "base": base,
        "pairs": len(pairs),
        "epochs": epochs,
        "rank": rank,
        "learning_rate": lr,
        "batch": batch * accumulate,
        "four_bit": four_bit,
        "seed": seed,
        "minutes": round((time.time() - start) / 60, 1),
        "gpu": torch.cuda.get_device_name(0),
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1),
        "log": [
            {k: round(v, 5) for k, v in h.items() if k in ("step", "loss", "eval_loss")}
            for h in trainer.state.log_history
            if "loss" in h or "eval_loss" in h
        ],
    }
    (out / "training.json").write_text(json.dumps(record, indent=1))
    return record
