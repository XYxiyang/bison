"""Cross-context interaction loss: same plate, same dose/time, Kd molecules x Lc contexts (cell lines);
target and prediction double-centered (remove per-molecule and per-context means), loss = 1 - Pearson per cell."""

# Allow direct execution from a checkout as well as module execution.
from pathlib import Path as _SourcePath
import sys as _source_sys

_source_root = str(_SourcePath(__file__).resolve().parents[3])
if _source_root not in _source_sys.path:
    _source_sys.path.insert(0, _source_root)

from collections import defaultdict
from workflows.molecular.config import *
from workflows.molecular.training.contrast_execution import build_delta_batch, view_contrast


class CrossCells:
    def __init__(self, panel):
        rows = np.asarray(panel.treated_rows, dtype=np.int64)
        keys = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        for r in rows:
            key = (str(canonical.normalized(panel.plate[r])), tuple(np.round(np.asarray(panel.scalars[r], dtype=np.float64), 6).tolist()))
            keys[key][int(panel.compound[r])][int(panel.context[r])].append(int(r))
        self.keys = []
        for k, comp in keys.items():
            multi = {c: v for c, v in comp.items() if len(v) >= 2}
            if len(multi) >= 2:
                self.keys.append((k, {c: {x: np.asarray(y, dtype=np.int64) for x, y in v.items()} for c, v in multi.items()}))
        if not self.keys:
            raise RuntimeError(f'{panel.dataset}: no multi-context cells')
        w = np.asarray([len(v) for _, v in self.keys], dtype=np.float64); self.probability = w / w.sum()
        self.summary = dict(cross_cells=len(self.keys), median_molecules=float(np.median(w)))

    def sample(self, rng, kd, lc):
        for _ in range(50):
            key, comp = self.keys[int(rng.choice(len(self.keys), p=self.probability))]
            names = list(comp); chosen = [names[int(i)] for i in rng.choice(len(names), size=min(kd, len(names)), replace=False)]
            common = set.intersection(*[set(comp[c]) for c in chosen])
            if len(common) >= 2 and len(chosen) >= 2:
                ctxs = sorted(common); ctxs = [ctxs[int(i)] for i in rng.choice(len(ctxs), size=min(lc, len(ctxs)), replace=False)]
                groups = [comp[c][x] for c in chosen for x in ctxs]
                return groups, (len(chosen), len(ctxs)), dict(cell=key, molecules=chosen, contexts=ctxs)
        raise RuntimeError('could not sample a molecule x context grid')


def double_center(x, kd, lc):
    x = x.view(kd, lc, -1)
    x = x - x.mean(0, keepdim=True) - x.mean(1, keepdim=True) + x.mean((0, 1), keepdim=True)
    return x.reshape(kd * lc, -1)


def cross_backward(model, tokenizer, panel, table, scale, cells, *, step, rank, world, kd, lc, weight, decoder_batch):
    device = next(model.parameters()).device
    rng = np.random.default_rng(np.random.SeedSequence([CONFIG['seed'], int(step), int(rank), 50331]))
    groups, (a, b), meta = cells.sample(rng, kd, lc)
    batch = rt.base.delta_to_device(build_delta_batch(panel, groups), table, device)
    records = []
    for view in (0, 1):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            delta, target, codes = view_contrast(model, tokenizer, batch, view=view, scale=scale, decoder_batch=decoder_batch)
        losses = 1 - rt.base.rowwise_pearson(double_center(delta.float(), a, b), double_center(target.float(), a, b))
        (losses.sum() * (weight / float(world * len(groups)))).backward()
        records.append(dict(view=view, loss=float(losses.detach().float().mean())))
        del losses, delta, target, codes
    del batch
    return dict(cell=meta['cell'], grid=[a, b], views=records)
