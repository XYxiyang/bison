"""Paths and integrity helpers for the frozen Bison inputs."""
from collections import OrderedDict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]

TOKENIZER = ROOT / 'outputs/adaptive_eb_discrete_unseen_drug_seed2027_all_data_hvg/tokenizer_seed2027'
TOKENS = TOKENIZER.parent / 'tokens_seed2027'
PREPARED = ROOT / 'artifacts/unseen_drug_seed2027_all_data_hvg/prepared'
FEATURES = ROOT / 'artifacts/dlm_features_unseen_drug_seed2027_all_data_hvg'
HANDOFF = ROOT / 'results/split_handoff_unseen_drug_seed2027_all_data_hvg'
REFERENCE = ROOT / 'artifacts/tokenizer_dlm_v2/reference'
TOKENIZER_SHA = 'f7fec875bc7c4e6c4abbae757df73221a9bada43800f7047558751adb97cd0e2'
ENV_SHA = 'db5daa35f28eeb61b7e55e570464a9e173c40265b7a493702fda344e4feafdc3'


def now():
    return datetime.now(timezone.utc).isoformat()


def write_new(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def tensor_sha(value):
    value = value.detach().cpu().contiguous()
    h = hashlib.sha256()
    h.update(str(value.dtype).encode())
    h.update(str(tuple(value.shape)).encode())
    h.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def state_sha(model):
    entries = [(name, tensor_sha(value)) for name, value in sorted(model.state_dict().items())]
    return hashlib.sha256(json.dumps(entries, separators=(',', ':')).encode()).hexdigest()


