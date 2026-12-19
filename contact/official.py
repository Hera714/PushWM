"""Author-released Push-T DINO-WM checkpoint for the project's shared scorer.

Source: OSF bmw48 /checkpoints/outputs.zip, file 67e17e214a42e7c96144a340,
member outputs/pusht/checkpoints/model_latest.pth. Its hydra.yaml specifies
three history frames. The upstream rollout starts at one observation and
adds predicted frames until the sliding three-frame context is full.
"""
import hashlib
from pathlib import Path
import zipfile

import numpy as np
import torch




SHA256 = "e909f0cec958fc0b49a79f2e85730ae6b5f83dee61a224705f91883eb3bb74c5"
# A subset of the original ZIP containing just byteorder and the raw storages
# read below. No pickle, optimizer state or unrelated environment weights.
INFERENCE_SHA256 = "0a5f63fce4f96901b76dd52cb7026d11e09640a4987832ca69d9e47898c2b391"


def _storage_ids():
    # Fixed layout of this specific archive, audited via pickletools.genops.
    # Only raw contiguous little-endian FP32 member payloads are consumed.
    ids = {"predictor.pos_embedding": 0,
           "predictor.transformer.norm.weight": 1,
           "predictor.transformer.norm.bias": 2,
           "action_encoder.patch_embed.weight": 461,
           "action_encoder.patch_embed.bias": 462,
           "proprio_encoder.patch_embed.weight": 463,
           "proprio_encoder.patch_embed.bias": 464}
    per_layer = ("0.norm.weight", "0.norm.bias", "0.to_qkv.weight",
                 "0.to_out.0.weight", "0.to_out.0.bias", None,
                 "1.net.0.weight", "1.net.0.bias", "1.net.1.weight",
                 "1.net.1.bias", "1.net.4.weight", "1.net.4.bias")
    for i in range(6):
        for j, field in enumerate(per_layer):
            if field is not None:  # Masks are rebuilt by the upstream ViTPredictor.
                ids[f"predictor.transformer.layers.{i}.{field}"] = 3 + 12*i + j
    return ids


def _load_official(model, checkpoint):
    # The original pickle contains whole modules and optimizers. Never execute
    # it. Bind the raw storage map to this exact SHA before parsing any members.
    ids = _storage_ids()
    template = model.state_dict()
    if template.keys() != ids.keys():
        raise ValueError(f"Unexpected model parameters: {template.keys() ^ ids.keys()}")
    with Path(checkpoint).open("rb") as fp:
        digest = hashlib.sha256()
        for block in iter(lambda: fp.read(8 * 1024**2), b""):
            digest.update(block)
        if digest.hexdigest() not in (SHA256, INFERENCE_SHA256):
            raise ValueError("Expected published DINO-WM Push-T checkpoint " + SHA256)
        fp.seek(0)
        with zipfile.ZipFile(fp) as z:
            if z.read("model_2/byteorder") != b"little":
                raise ValueError("Unexpected checkpoint byte order")
            state = {}
            for key, i in ids.items():
                raw = z.read(f"model_2/data/{i}")
                arr = np.frombuffer(raw, dtype="<f4").reshape(tuple(template[key].shape))
                state[key] = torch.from_numpy(arr.copy())
    model.load_state_dict(state, strict=True)
