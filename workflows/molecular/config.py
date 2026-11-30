"""Configuration and checkpoint loading for the molecular-effect model."""
import json, os, sys, socket, time, hashlib, subprocess, math
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
W = HERE.parents[1]
RUNS = HERE / 'runs'
PYTHON = sys.executable
from workflows.shared import runtime as rt
from workflows.shared.training import optimized_execution, training_execution
from workflows.shared.view_routing import bind_panel
from bison.inference import sample_full_dlm as sampling
from bison.evaluation import plate_matched_control_eval as canonical

DATASETS = list(rt.DATASETS)
SCHEDULE = rt.PLAN / 'planned_schedule.npz'
CONFIG = dict(lr_peak=1e-4, lr_floor=1e-5, warmup=100, weight_decay=0.05, clip=1.0, contrast_weight=10.0,
              molecules_per_cell=6, min_molecules=3, seed=2027, decoder_batch=16,
              joint_steps=4000, joint_val_every=1000, joint_schedule_start=80000,
              adapt_steps=1500, adapt_val_every=500, solo_extra_steps=1500,
              selection='mean over run datasets of the mean Full/HVG within-plate drug-contrast Pearson on complete VAL',
              original_losses='token CE (1/8 per rank) + 2.5 x group Pearson per view kept unchanged; contrast added',
              test_used=False)


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return rt.sha(path)


def write(path, value):
    rt.write_json(path, value)


def log(event, **kw):
    value = dict(at=now(), event=event); value.update(kw)
    print(json.dumps(value, allow_nan=False, default=str), flush=True)


def lr_at(update, total):
    c = CONFIG
    if update < c['warmup']:
        return c['lr_peak'] * (update + 1) / c['warmup']
    progress = (update - c['warmup']) / max(1, total - c['warmup'])
    return c['lr_floor'] + (c['lr_peak'] - c['lr_floor']) * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def resolve_checkpoint(path):
    return Path(path).expanduser()
