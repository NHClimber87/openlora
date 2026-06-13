"""Stage 2 — QLoRA fine-tune.

Trains a LoRA adapter on the JSONL produced by stage 1, using a 4-bit frozen
base (QLoRA). Heavy deps (torch / transformers / peft / trl / bitsandbytes /
datasets) are imported lazily so ``--dry-run`` works in a network-free, CPU-only
environment for CI smoke tests.

Quickstart::

    # in a CUDA-enabled venv:
    pip install "openlora[train]"
    openlora-train --adapter code-docstrings --base Qwen/Qwen2.5-7B-Instruct

VRAM: a 7B QLoRA (NF4 + double-quant + gradient checkpointing) needs roughly
10-12 GB free. Larger bases need more — see ``--rank`` and the comments below.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import Config
from .manifest import load_manifest, now_iso, read_jsonl, save_manifest, update_adapter

# Default LoRA target modules. Attention + FFN projections is the standard,
# high-signal set for a DENSE transformer.
TARGET_MODULES_DENSE = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

# For a fused-MoE base, gate/up/down_proj live INSIDE every routed expert.
# Targeting them by bare name on an unpruned N-expert model = a peft adapter
# explosion (N_experts x 3 x N_layers adapters). For an unpruned MoE, target
# ATTENTION ONLY; that is where a dense-style adapter gets most of its signal
# anyway. (Only LoRA the experts' FFN linears on a *pruned* MoE where the
# remaining adapter count is tractable.)
TARGET_MODULES_MOE_ATTN = ["q_proj", "k_proj", "v_proj", "o_proj"]


def check_free_vram_gb() -> float:
    """Return free VRAM on cuda:0 in GiB, or 0.0 if torch/CUDA is unavailable."""
    try:
        import torch

        if torch.cuda.is_available():
            free, _total = torch.cuda.mem_get_info(0)
            return free / 1024**3
    except Exception:
        pass
    return 0.0


def load_datasets(train_path: Path, eval_path: Path):
    """Load train/eval JSONL into HuggingFace Datasets (lazy import)."""
    from datasets import Dataset

    return Dataset.from_list(read_jsonl(train_path)), Dataset.from_list(read_jsonl(eval_path))


def format_messages(example: dict, tokenizer) -> dict:
    """Render a messages-list example to a single training string via the
    tokenizer's chat template, with a plain fallback if none is defined."""
    messages = example["messages"]
    try:
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    except Exception:
        parts = [f"<|{m['role'].upper()}|>\n{m['content']}\n<|END|>" for m in messages]
        text = "\n".join(parts)
    return {"text": text}


def train(
    adapter_name: str,
    cfg: Config,
    base_model: str,
    rank: int,
    epochs: int,
    dry_run: bool,
    min_vram_gb: float,
    is_moe: bool,
) -> None:
    print(f"\n=== OpenLoRA Training: {adapter_name} ===")

    train_path = cfg.training_data_dir / adapter_name / "train.jsonl"
    eval_path = cfg.training_data_dir / adapter_name / "eval.jsonl"
    if not train_path.exists():
        print(f"ERROR: training data not found: {train_path}")
        print(f"Run first: openlora-data-gen --adapter {adapter_name}")
        sys.exit(1)

    free_gb = check_free_vram_gb()
    print(f"  GPU free VRAM: {free_gb:.1f} GB")
    if free_gb < min_vram_gb and not dry_run:
        print(f"ERROR: need >= {min_vram_gb:.0f} GB free VRAM for QLoRA. Currently {free_gb:.1f} GB.")
        print("Stop any inference server holding the card, or set CUDA_VISIBLE_DEVICES to a free GPU.")
        sys.exit(1)

    if dry_run:
        print("  DRY RUN — validating data shape only (no torch, no training)")
        train_records = read_jsonl(train_path)
        eval_records = read_jsonl(eval_path)
        # Validate the chat-pair shape without importing torch/datasets.
        for rec in train_records[:5]:
            assert "messages" in rec, "each record must have a 'messages' list"
            roles = [m["role"] for m in rec["messages"]]
            assert "user" in roles and "assistant" in roles, "need user + assistant turns"
        print(f"  Train records: {len(train_records)}, Eval records: {len(eval_records)}")
        print("  Dry run complete — data shape validated.")
        return

    # --- heavy imports only when actually training ---
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from peft import LoraConfig, TaskType, get_peft_model
        from trl import SFTConfig, SFTTrainer
    except ImportError as exc:
        print(f"ERROR: missing training dependency: {exc}")
        print('Install the training extra: pip install "openlora[train]"')
        sys.exit(1)

    target_modules = TARGET_MODULES_MOE_ATTN if is_moe else TARGET_MODULES_DENSE
    print(f"  Base model: {base_model}")
    print(f"  Rank: {rank}, Alpha: {rank * 2}, Epochs: {epochs}")
    print(f"  Target modules: {target_modules}")

    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0

    # QLoRA quant config.
    #
    # EARNED PAIN: `llm_int8_enable_fp32_cpu_offload` + `max_memory` are
    # MULTI-GPU ONLY. On a SINGLE card where the model fits, enabling CPU offload
    # *permits* device_map="auto" to offload modules to CPU -> accelerate attaches
    # meta-device hooks -> `Params4bit.__new__() _is_hf_initialized` crash on
    # recent transformers/bitsandbytes. With NO offload permission and NO
    # max_memory the whole model stays on the one GPU, no meta hooks fire, and it
    # loads clean. So: only enable offload/max_memory when n_gpu > 1.
    bnb_kwargs = dict(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    if n_gpu > 1:
        bnb_kwargs["llm_int8_enable_fp32_cpu_offload"] = True
    bnb_config = BitsAndBytesConfig(**bnb_kwargs)

    max_memory = None
    if n_gpu > 1:
        max_memory = {i: "22GiB" for i in range(n_gpu)}
        max_memory["cpu"] = "96GiB"
        print(f"  Multi-GPU ({n_gpu}) load: max_memory={max_memory}")

    try:
        import flash_attn  # noqa: F401

        attn_impl = "flash_attention_2"
    except Exception:
        attn_impl = "sdpa"
    print(f"  Attention impl: {attn_impl}")

    # EARNED PAIN: single-GPU -> device_map={"":0} forces the WHOLE model onto
    # cuda:0 with NO accelerate dispatch/offload machinery. device_map="auto" on
    # one card can conservatively offload a sliver to CPU, which then either
    # hard-errors (offload forbidden) or trips the meta-hook bug above. {"":0}
    # sidesteps both: if the 4-bit footprint fits the card it loads clean; if
    # not, you get an honest CUDA OOM. Multi-GPU keeps "auto"+max_memory.
    device_map = {"": 0} if n_gpu == 1 else "auto"
    print(f"  Loading base model (4-bit)... device_map={device_map}")
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map=device_map,
        max_memory=max_memory,
        attn_implementation=attn_impl,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    lora_config = LoraConfig(
        r=rank,
        lora_alpha=rank * 2,
        target_modules=target_modules,
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    print("  Loading training data...")
    train_ds, eval_ds = load_datasets(train_path, eval_path)
    train_ds = train_ds.map(lambda x: format_messages(x, tokenizer))
    eval_ds = eval_ds.map(lambda x: format_messages(x, tokenizer))

    adapter_out = cfg.lora_dir / f"{adapter_name}-{base_model.split('/')[-1].lower()}"
    adapter_out.mkdir(parents=True, exist_ok=True)

    sft_config = SFTConfig(
        output_dir=str(adapter_out),
        num_train_epochs=epochs,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=16,  # effective batch 16
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        bf16=True,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",  # paged 8-bit Adam — spills optimizer-state spikes to host
        packing=False,
        max_length=2048,
        dataset_text_field="text",
        logging_steps=5,
        eval_strategy="epoch",
        eval_accumulation_steps=1,
        # EARNED PAIN: without prediction_loss_only the eval loop materializes the
        # full-vocab logits tensor (gigabytes) and OOMs at the epoch boundary.
        prediction_loss_only=True,
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        dataloader_num_workers=2,
        report_to="none",
        seed=42,
    )

    print(f"  Training -> {adapter_out}")
    trainer = SFTTrainer(
        model=model,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        args=sft_config,
    )
    trainer.train()

    print(f"  Saving adapter to {adapter_out}...")
    model.save_pretrained(adapter_out)
    tokenizer.save_pretrained(adapter_out)

    manifest = load_manifest(cfg.manifest_path)
    update_adapter(
        manifest,
        adapter_name,
        {
            "status": "trained",
            "safetensors_path": str(adapter_out),
            "trained_at": now_iso(),
            "rank": rank,
            "epochs": epochs,
            "base_model_hf": base_model,
        },
    )
    save_manifest(cfg.manifest_path, manifest)

    print(f"\nTraining complete: {adapter_name}")
    print(f"  Adapter saved: {adapter_out}")
    print("\nNext step — convert to GGUF for llama.cpp hot-loading:")
    print("  python3 /path/to/llama.cpp/convert_lora_to_gguf.py \\")
    print(f"    --base <base_model.gguf> --lora {adapter_out} \\")
    print(f"    --outfile {cfg.lora_dir}/{adapter_name}.gguf")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="OpenLoRA Stage 2 — QLoRA training")
    parser.add_argument("--adapter", required=True, help="adapter name (matches a stage-1 corpus)")
    parser.add_argument("--config", help="path to openlora.yaml")
    parser.add_argument("--base", help="base model HF id or local safetensors dir (overrides config)")
    parser.add_argument("--rank", type=int, default=16, help="LoRA rank (default 16)")
    parser.add_argument("--epochs", type=int, default=3, help="training epochs (default 3)")
    parser.add_argument("--min-vram-gb", type=float, default=10.0, help="abort if less free VRAM than this")
    parser.add_argument("--moe", action="store_true", help="base is a fused-MoE — target attention only")
    parser.add_argument("--dry-run", action="store_true", help="validate data + shape without training")
    args = parser.parse_args(argv)

    cfg = Config.load(args.config)
    base_model = args.base or cfg.base_model
    train(
        adapter_name=args.adapter,
        cfg=cfg,
        base_model=base_model,
        rank=args.rank,
        epochs=args.epochs,
        dry_run=args.dry_run,
        min_vram_gb=args.min_vram_gb,
        is_moe=args.moe,
    )


if __name__ == "__main__":
    main()
