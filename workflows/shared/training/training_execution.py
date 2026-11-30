"""Same R2 objective, complete groups, and CE stream; execution-only batching."""

# Allow direct execution from a checkout as well as module execution.
from pathlib import Path as _SourcePath
import sys as _source_sys

_source_root = str(_SourcePath(__file__).resolve().parents[3])
if _source_root not in _source_sys.path:
    _source_sys.path.insert(0, _source_root)

import workflows.shared.training.optimized_execution as execution


def backward_step(model,tokenizer,panel,table,scale,mapping,**kwargs):
    from workflows.shared.view_routing import bind_panel
    bind_panel(model, panel)
    # Small gene panels can process more independent rows within the same memory budget.
    batch=128 if len(panel.gene_ids)<=4096 else 32
    return execution.backward_step(model,tokenizer,panel,table,scale,mapping,
                                   reference_batch=batch,decoder_batch=batch,
                                   balance=True,cached=False,**kwargs)
