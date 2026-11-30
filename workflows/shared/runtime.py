"""Local joint R2 adapter. Original training, sampling and scoring code is read-only."""

# Allow direct execution from a checkout as well as module execution.
from pathlib import Path as _SourcePath
import sys as _source_sys

_source_root = str(_SourcePath(__file__).resolve().parents[2])
if _source_root not in _source_sys.path:
    _source_sys.path.insert(0, _source_root)

import hashlib
import importlib.util
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
IMPORT = Path(os.environ.get('BISON_IMPORT_ROOT', HERE.parents[1] / 'assets' / 'bundle')).resolve()
BUNDLE = IMPORT / 'extracted/bison_dlm_small_20260909_v1'
PLAN = IMPORT / 'joint8_planning_20260909'
R2 = BUNDLE / 'outputs/r2_sqrt8_20260908'
PHASE1 = BUNDLE / 'outputs/r2_sqrt8_phase1_fallback_20260908'
sys.path.insert(0, str(BUNDLE))
sys.path.insert(0, str(R2))

# Python 3.10 compatibility, retaining actual SHA256 byte verification.
if not hasattr(hashlib, 'file_digest'):
    def file_digest(stream, algorithm):
        h = hashlib.new(algorithm)
        while block := stream.read(8 << 20):
            h.update(block)
        return h
    hashlib.file_digest = file_digest

import recipe as solo
import train_run as solo_train
import inference as solo_inference
from bison.evaluation import plate_matched_control_eval as canonical
from scripts.multi_ae_v2.project_source_receipt_v2 import read_receipt
from bison.data.chemical_episode_integration import TrainRowsOnly
from bison.data.export_discrete_tokens import array_sha256

sys.path.insert(0, str(PHASE1))
import control_protocol


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


phase_recipe = load_module('joint_phase_recipe', PHASE1 / 'recipe.py')
phase_inference = load_module('joint_phase_inference', HERE / 'inference/phase_inference.py')
solo_inference = load_module('view_matched_inference', HERE / 'inference/native_inference.py')
phase_scorer = load_module('joint_phase_scorer', PHASE1 / 'val_eval.py')
assets, base, original = solo.assets, solo.base, solo.original
DATASETS = tuple(solo.ALL_DATASETS)
CONFIG_PATH = HERE.parents[1] / 'configs' / 'shared_training.json'
CONFIG = json.loads(CONFIG_PATH.read_text())
SOURCE_RECEIPT = Path(os.environ.get('BISON_SOURCE_RECEIPT', IMPORT / 'bundle_source_receipt.json'))
LOCAL_RECEIPT = os.environ.get('BISON_LOCAL_RECEIPT')


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def environment():
    return dict(python=platform.python_version(), executable=sys.executable,
                torch=torch.__version__, torch_cuda=torch.version.cuda,
                numpy=np.__version__, pandas=pd.__version__,
                torch_path=str(Path(torch.__file__).resolve()), machine=platform.machine())


def original_bindings():
    result = {}
    for file in [R2 / 'preflight_v2.json', PHASE1 / 'preflight_v1.json']:
        result.update({d: e['binding'] for d, e in json.loads(file.read_text())['datasets'].items()})
    return result


def original_path(path):
    prefix = '/data/liuzicheng/lyf/bison/'
    if not path.startswith(prefix):
        raise ValueError(f'Unknown historical root: {path}')
    return BUNDLE / path[len(prefix):]


def guard(*, full_data=False):
    receipt = read_receipt(SOURCE_RECEIPT, check_inventory=True)
    if LOCAL_RECEIPT is not None:
        inputs = json.loads(Path(LOCAL_RECEIPT).read_text())['data']
        for path, record in inputs.items():
            if Path(path).stat().st_size != record['bytes']:
                raise ValueError(f'Bound input changed: {path}')
            if full_data and sha(path) != record['sha256']:
                raise ValueError(f'Input bytes changed: {path}')
    if sha(assets.TOKENIZER / 'checkpoint.pt') != assets.TOKENIZER_SHA:
        raise ValueError('Original frozen tokenizer checkpoint differs')
    return receipt


def load_tokenizer():
    if sha(assets.TOKENIZER / 'checkpoint.pt') != assets.TOKENIZER_SHA:
        raise ValueError('Original frozen tokenizer SHA mismatch')
    model, _, run = base.load_tokenizer(assets.TOKENIZER, torch.device('cpu'))
    summary = json.loads((assets.TOKENS / 'tokens_summary.json').read_text())
    if (summary['tokenizer_checkpoint_sha256'] != assets.TOKENIZER_SHA
            or run['reference']['mode'] != 'eb' or hasattr(model, 'panel_embed')
            or model.n_slots != 128 or list(model.quantizer.levels) != [8, 8, 8, 6, 5]):
        raise ValueError('Original tokenizer architecture/cache binding mismatch')
    return model.requires_grad_(False).eval(), run, summary


def load_panel(dataset, run, summary):
    expected = original_bindings()[dataset]
    scale = float(run['panel_scaling']['factors'][base.PANEL_OF[dataset]])
    cls = phase_recipe.FullReferencePanel if dataset == 'l1000_phase1' else solo.FullReferencePanel
    panel = cls(dataset, 'train', token_root=assets.TOKENS, token_summary=summary,
                prepared_root=assets.PREPARED, handoff_root=assets.HANDOFF,
                reference_root=assets.REFERENCE, feature_root=assets.FEATURES, tokenizer_scale=scale)
    if len(panel.rows) != solo.TRAIN_ROWS[dataset] or panel.delta_invalid_rows or panel.delta_excluded_groups:
        raise ValueError(f'{dataset}: incomplete TRAIN rows or response groups')
    if scale != expected['scale'] or len(panel.delta_groups) != expected['response_groups_available']:
        raise ValueError(f'{dataset}: source scale/group binding differs')
    hvg = np.load(assets.TOKENS / f'{dataset}_hvg_tokens.npy', mmap_mode='r')
    if hvg.shape != panel.tokens.shape:
        raise ValueError('Native Full/HVG token shapes differ')
    for view, local in [('full', np.arange(len(panel.gene_ids))), ('hvg', panel.hvg_local)]:
        ids = np.load(assets.TOKENS / f'{dataset}_{view}_gene_ids.npy')
        if (not np.array_equal(local, np.load(assets.TOKENS / f'{dataset}_{view}_local.npy'))
                or not np.array_equal(ids, panel.gene_ids[local])
                or array_sha256(ids) != summary['datasets'][dataset]['views'][view]['gene_axis_sha256']):
            raise ValueError('Ordered native gene/token cache binding differs')
    coverage = {}
    for split in ('train', 'val', 'test'):
        if dataset == 'l1000_phase1':
            coverage[split] = control_protocol.coverage_report(panel, split)
        else:
            rows = np.flatnonzero((panel.partition == split) & ~panel.is_control)
            if not len(rows) or np.any(panel.condition[rows] == ''):
                raise ValueError('Unlabelled/empty treatment split')
            for r in rows:
                if panel.control_matcher.match(panel.observed_context[r], panel.plate[r], panel.time[r]).level == 'invalid':
                    raise ValueError('Exact TRAIN control missing')
            groups = canonical.group_positions(panel.observed_context[rows], panel.condition[rows], panel.time[rows])
            coverage[split] = dict(treated_rows=len(rows), biological_groups=len(groups))
    if coverage != expected['coverage']:
        raise ValueError(f'{dataset}: coverage differs from original complete split contract')
    panel.values = TrainRowsOnly(panel.values, panel.partition)
    panel.tokens = TrainRowsOnly(panel.tokens, panel.partition)
    panel.hvg_tokens = TrainRowsOnly(hvg, panel.partition)
    panel.control_matcher.values = panel.values
    if dataset == 'l1000_phase1':
        panel.strict_control_matcher.values = panel.values
    mapping = solo.row_group_map(panel)
    binding = dict(dataset=dataset, coverage=coverage, scale=scale,
                   tokenizer_checkpoint_sha256=assets.TOKENIZER_SHA,
                   scope='joint8_shared_DLM', train_rows=len(panel.rows))
    return panel, scale, mapping, binding


def new_model(tokenizer):
    torch.manual_seed(2027)
    model = original.DualViewDLM(tokenizer.genes.identity.weight.detach().cpu(),
                                reference_tokens=128, morgan_bits=2048)
    if sum(p.numel() for p in model.parameters() if p.requires_grad) != 6450787:
        raise ValueError('DLM parameter count differs')
    if assets.state_sha(model) != '29e32ba45b8ad64fa8d3a218cf7378fa966ffc781be4f4e755de22eb8ac9b013':
        raise ValueError('Fresh model initialization differs from single-dataset R2')
    from workflows.shared.view_routing import install
    install(model)
    return model


def joint_binding():
    return dict(contract='joint8_R2_viewmatched_20260911_v1', config_sha256=sha(CONFIG_PATH),
                local_receipt_sha256=sha(LOCAL_RECEIPT) if LOCAL_RECEIPT else None,
                tokenizer_checkpoint_sha256=assets.TOKENIZER_SHA,
                datasets=list(DATASETS), trainable_parameters=6450787)


def generate(model, tokenizer, item, table, checkpoint, output, split, steps, *, canary=False):
    panel, scale, _, binding = item
    from workflows.shared.view_routing import bind_panel
    bind_panel(model, panel)
    function = phase_inference.generate if panel.dataset == 'l1000_phase1' else solo_inference.generate
    return function(model, tokenizer, panel, table, scale, binding, checkpoint_path=checkpoint,
                    output_root=output, split=split, steps=steps, source_receipt=SOURCE_RECEIPT, canary=canary)


def score(dataset, prediction, output, split, label):
    module = phase_scorer if dataset == 'l1000_phase1' and split == 'val' else canonical
    records = module.evaluate_dataset(dataset=dataset, model_roots={label: prediction},
                                     prepared_root=assets.PREPARED, handoff_root=assets.HANDOFF,
                                     output_root=output, split_name=split)
    expected = original_bindings()[dataset]['coverage'][split]
    if len(records) != 2 or {r['space'] for r in records} != {'full', 'hvg'}:
        raise ValueError('Both native views must be scored')
    for r in records:
        if (r['rows'] != expected['treated_rows'] or r['groups'] != expected['biological_groups']
                or r['valid_pearson_groups'] != r['groups'] or r['valid_baseline_groups'] != r['groups']
                or not np.isfinite(r['pearson_delta'])):
            raise ValueError('Incomplete or undefined primary group metric')
        r['strict_exact_control'] = not (dataset == 'l1000_phase1' and split == 'val')
    write_json(output / 'scores.json', records)
    return records


def reduce_gradients(model, group):
    """SUM already-global-normalized FP32 gradients directly on GPUs."""
    import torch.distributed as dist
    parameters=[p for p in model.parameters() if p.requires_grad]
    if any(p.grad is None for p in parameters):raise ValueError('Missing trainable gradient')
    flat=torch.cat([p.grad.detach().float().flatten() for p in parameters])
    if not torch.isfinite(flat).all():raise ValueError('Nonfinite local GPU gradient')
    dist.all_reduce(flat,op=dist.ReduceOp.SUM,group=group)
    if not torch.isfinite(flat).all():raise ValueError('Nonfinite global GPU gradient')
    offset=0
    for p in parameters:
        p.grad.copy_(flat[offset:offset+p.numel()].view_as(p));offset+=p.numel()
