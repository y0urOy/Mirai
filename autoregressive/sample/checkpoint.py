"""Load a generator for the single-GPU and distributed samplers."""

from argparse import Namespace
from pathlib import Path

import torch


def load_gpt_weights(model, path, *, from_fsdp=False, ema=False):
    if Path(path).suffix == ".safetensors":
        from safetensors.torch import load_file

        model.load_state_dict(load_file(str(path), device="cpu"), strict=True)
        return

    # Training checkpoints can include projection heads discarded at inference.
    if hasattr(torch.serialization, "safe_globals"):
        # Mirai's training scripts save their argparse namespace alongside the weights.
        with torch.serialization.safe_globals([Namespace]):
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    else:
        checkpoint = torch.load(path, map_location="cpu")
    if from_fsdp:
        weights = checkpoint
    else:
        for key in ("model", "module", "state_dict"):
            if key in checkpoint:
                weights = checkpoint[key]
                break
        else:
            raise ValueError("Unrecognized GPT checkpoint. Use --from-fsdp for a raw state dict.")
    model.load_state_dict(weights, strict=False)
    if ema:
        if "ema" in checkpoint:
            model.load_state_dict(checkpoint["ema"], strict=False)
            print("Loaded EMA weights for GPT model.")
        else:
            print("WARNING: EMA weights not found in checkpoint. Using normal weights.")
