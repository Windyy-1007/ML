"""
PHOBERT FEATURE EXTRACTION
PhoBERT is used as a frozen feature extractor.
No fine-tuning or classifier training is performed in this module.

Purpose:
    Extract contextual embeddings from Vietnamese news headlines
    using a pretrained PhoBERT model for Clickbait Detection.

Main Tasks:
    1. Load the fixed Train / Validation / Test datasets.
    2. Apply PhoBERT-compatible Vietnamese text preprocessing.
    3. Load the pretrained PhoBERT tokenizer and model.
    4. Extract contextual embeddings using two pooling methods:
       - CLS Pooling: First-token representation.
       - Mean Pooling: Average of non-padding token embeddings.
    5. Perform inference in batches using GPU or CPU.
    6. Save embeddings (.npy), labels, record IDs,
       and extraction metadata (.json).
    7. Provide a helper function to reload saved embeddings.

Experimental Objective:
    Compare CLS and Mean Pooling representations and evaluate
    their effectiveness with traditional Machine Learning models.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from modules.config import ROOT
from modules.preprocess import get_config, load_split_frames, preprocess_splits


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")          
    if torch.backends.mps.is_available():
        return torch.device("mps")         
    return torch.device("cpu")


def load_phobert(model_name: str, device: torch.device):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()
    return tokenizer, model                            


@torch.no_grad()                            
def embed(texts: list[str], tokenizer, model, device, max_length: int = 64, batch_size: int = 32):
    cls_parts, mean_parts, n_at_limit = [], [], 0
    for start in range(0, len(texts), batch_size):
        batch = tokenizer(texts[start:start + batch_size], padding=True, truncation=True,
                          max_length=max_length, return_tensors="pt").to(device)
        hidden = model(**batch).last_hidden_state                
        mask = batch["attention_mask"].unsqueeze(-1).float()     

        cls_parts.append(hidden[:, 0].cpu().numpy())
        mean_parts.append(((hidden * mask).sum(1) / mask.sum(1)).cpu().numpy())

        n_at_limit += int((batch["attention_mask"].sum(1) == max_length).sum())
    return np.concatenate(cls_parts), np.concatenate(mean_parts), n_at_limit


def extract_and_save(model_name: str = "vinai/phobert-base", preset: str = "phobert",
                     max_length: int = 64, batch_size: int = 32, processed_dir=None, out_dir=None) -> None:
    if max_length > 256:
        raise ValueError("PhoBERT accepts at most 256 tokens.")
    out_dir = Path(out_dir) if out_dir else ROOT / "features" / "phobert"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Read the fixed split; preset "phobert" = word-segmented, case kept ("Việt_Nam").
    frames = load_split_frames(processed_dir)
    texts = preprocess_splits(frames, preset)

    # 2. Load the pretrained tokenizer + model once.
    device = get_device()
    tokenizer, model = load_phobert(model_name, device)
    print(f"device={device}  model={model_name}  example input: {texts['train'][0]}")

    # 3. Embed each split and save as .npy.
    shapes, at_limit = {}, {}
    for split in ("train", "val", "test"):
        cls, mean, at_limit[split] = embed(texts[split], tokenizer, model, device, max_length, batch_size)
        np.save(out_dir / f"{split}_cls.npy", cls.astype(np.float32))
        np.save(out_dir / f"{split}_mean.npy", mean.astype(np.float32))
        np.save(out_dir / f"{split}_labels.npy", frames[split]["label"].to_numpy())
        np.save(out_dir / f"{split}_ids.npy", frames[split]["record_id"].to_numpy(dtype=str))
        shapes[split] = list(cls.shape)
        print(f"  {split:<5} {shapes[split]}  ({at_limit[split]} titles reached max_length={max_length})")

    # 4. Save the settings so the features can be reproduced.
    meta = {
        "model": model_name,
        "frozen": True,
        "poolings": ["cls", "mean"],
        "max_length": max_length,
        "batch_size": batch_size,
        "preprocess_preset": preset,
        "preprocess": get_config(preset).to_dict(),
        "shapes": shapes,
        "titles_at_max_length": at_limit,
        "device": str(device),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved to {out_dir}")


def load_embeddings(split: str, pooling: str = "cls", features_dir=None):
    base = Path(features_dir) if features_dir else ROOT / "features" / "phobert"
    return np.load(base / f"{split}_{pooling}.npy"), np.load(base / f"{split}_labels.npy")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="vinai/phobert-base")
    parser.add_argument("--preset", default="phobert", help="preprocessing preset (must use word segmentation)")
    parser.add_argument("--max-length", type=int, default=64, help="max tokens per title (<= 256)")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    extract_and_save(args.model, args.preset, args.max_length, args.batch_size)
