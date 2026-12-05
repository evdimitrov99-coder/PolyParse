"""Loading the released weights.

The model is a fine-tuned MolScribe. The released file `model.safetensors` holds only the weights (no optimizer
state, no pickle): tensors are stored as `encoder.<name>` and `decoder.<name>`, and MolScribe's training arguments are
in the safetensors metadata under `args` (JSON). `load_checkpoint` turns it back into the dict MolScribe expects
({"encoder": ..., "decoder": ..., "args": ...}); `install_torch_load_hook` makes `torch.load(<path>.safetensors)`
return that dict, so the unchanged runner and MolScribe code can be pointed at the .safetensors file.
A MolScribe-style .pth checkpoint (the original training output) is loaded by torch as before.
"""
from __future__ import annotations

import json
import os
import struct

_DTYPES = {"F64": "float64", "F32": "float32", "F16": "float16", "BF16": "bfloat16", "I64": "int64",
           "I32": "int32", "I16": "int16", "I8": "int8", "U8": "uint8", "BOOL": "bool"}


def _read_safetensors(path):
    """(tensors, metadata). Uses the `safetensors` package when installed, else a small reader of the format
    (8-byte little-endian header length, JSON header, raw little-endian tensor bytes)."""
    import torch
    try:
        from safetensors import safe_open
        tensors = {}
        with safe_open(path, framework="pt") as f:
            meta = f.metadata() or {}
            for k in f.keys():
                tensors[k] = f.get_tensor(k)
        return tensors, meta
    except ImportError:
        pass
    with open(path, "rb") as fh:
        (n,) = struct.unpack("<Q", fh.read(8))
        header = json.loads(fh.read(n).decode("utf-8"))
        data = bytearray(fh.read())
    meta = header.pop("__metadata__", {}) or {}
    tensors = {}
    for k, info in header.items():
        a, b = info["data_offsets"]
        dt = getattr(torch, _DTYPES[info["dtype"]])
        buf = data[a:b]
        t = torch.frombuffer(buf, dtype=dt) if b > a else torch.empty(0, dtype=dt)
        tensors[k] = t.reshape(info["shape"]).clone()
    return tensors, meta


def load_checkpoint(path):
    """A MolScribe checkpoint dict from model.safetensors."""
    tensors, meta = _read_safetensors(str(path))
    states = {"encoder": {}, "decoder": {}}
    for k, v in tensors.items():
        part, name = k.split(".", 1)
        states[part][name] = v
    states["args"] = json.loads(meta.get("args", "{}"))
    return states


def install_torch_load_hook():
    """torch.load(x.safetensors) -> load_checkpoint(x); every other call goes to torch.load unchanged."""
    import torch
    if getattr(torch.load, "_polyparse_hook", False):
        return
    orig = torch.load

    def load(f, *args, **kwargs):
        if isinstance(f, (str, os.PathLike)) and str(f).lower().endswith(".safetensors"):
            return load_checkpoint(f)
        return orig(f, *args, **kwargs)

    load._polyparse_hook = True
    torch.load = load


def convert_pth(src, dst):
    """Write model.safetensors from a MolScribe .pth (weights only). Needs the `safetensors` package."""
    import torch
    from safetensors.torch import save_file
    s = torch.load(src, map_location="cpu", weights_only=False)
    flat = {f"{part}.{k}": v.contiguous() for part in ("encoder", "decoder") for k, v in s[part].items()}
    save_file(flat, dst, metadata={"args": json.dumps(s["args"], sort_keys=True), "format": "pt",
                                   "source": os.path.basename(str(src))})
