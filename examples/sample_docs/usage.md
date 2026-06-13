# Sample Documentation Corpus

This markdown file is part of the demo corpus that OpenLoRA's `data-gen` stage
scrapes into training pairs. Section headers (`##`) become the "question" and the
section body becomes the "answer". Replace this folder with your own docs.

## Installing the toolkit

OpenLoRA is a pure-Python package for the data-gen and manager stages, with an
optional `train` extra that pulls in the heavy CUDA training stack (torch, peft,
trl, bitsandbytes, datasets). Install the base package to scrape corpora and
manage adapters; install the `train` extra on a CUDA-enabled machine to fine-tune.

## Running a corpus scrape

Point the data-gen stage at any folder of markdown and source files. It walks the
tree, extracts function/class docstrings from Python files and section bodies from
markdown files, builds chat-format records, and splits them 80/20 into train and
eval JSONL. The result is a ready-to-train corpus plus a manifest entry marking
the adapter as `data-ready`.

## Hot-loading an adapter

Once an adapter is trained and converted to GGUF, the manager stage loads it into
a running llama-server through the `/lora` HTTP endpoint. No server restart is
required, the multi-gigabyte base weights stay resident, and the swap takes
milliseconds. Set the scale to 0 to fall back to the base model.
