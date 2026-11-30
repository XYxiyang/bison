"""Separate CPU scorer: only this process indexes heldout expression values."""

# Allow direct execution from a checkout as well as module execution.
from pathlib import Path as _SourcePath
import sys as _source_sys

_source_root = str(_SourcePath(__file__).resolve().parents[3])
if _source_root not in _source_sys.path:
    _source_sys.path.insert(0, _source_root)

import argparse
from pathlib import Path
import torch
import workflows.shared.runtime as rt


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', choices=rt.DATASETS, required=True)
    p.add_argument('--prediction', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--split', choices=['val', 'test'], required=True)
    p.add_argument('--label', required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    rt.guard()
    rt.score(a.dataset, a.prediction, a.output, a.split, a.label)
    if torch.cuda.is_initialized():
        raise ValueError('CPU scorer initialized CUDA')
    print('SCORE_COMPLETE', a.dataset, a.split, flush=True)
