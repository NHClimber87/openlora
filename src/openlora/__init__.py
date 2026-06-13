"""OpenLoRA — corpus-to-hotload LoRA lifecycle for local llama.cpp servers.

A four-stage CLI lifecycle:

    1. data-gen   : scrape a markdown/code corpus into chat-formatted JSONL pairs
    2. train      : QLoRA fine-tune a base model on that JSONL (PEFT/TRL/bitsandbytes)
    3. convert    : (external) PEFT adapter -> GGUF via llama.cpp's converter
    4. manage     : hot-load / unload the adapter into a running llama-server with
                    NO server restart, via llama.cpp's /lora endpoint

The manifest (a single JSON file) is the spine that ties the stages together.
"""

__version__ = "0.1.0"
