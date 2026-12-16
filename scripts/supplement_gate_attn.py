"""Task 3a/3b: ArtifactGate causal ablation + attention maps (frozen weights).

Conditions (gate = learned g/t inside ArtifactGate; covariates in the deployed
pipeline are computed from RAW flux, the gate acts on the spectrum INSIDE the
model wrapper):
  (a) orig       : gate active, covariates from raw flux            (deployed)
  (b) id_keepcov : gate forced to identity, covariates unchanged (raw flux)
  (c) id_recompcov: gate identity, covariates recomputed from the GATED
                   spectrum (what a gate-before-cov pipeline would see) -
                   isolates the covariate pathway from the spectrum pathway
Single process, test flux staged on GPU once; VmRSS stays ~1.5 GB.
"""
import argparse, json, sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
sys.path.insert(0, '.')
from src import data_mmap as dm
from src.eval_test import build_from_run, make_cov
from src.models.adapters import XFeHead

def row_err(pred, true, sd):
    return np.abs(pred - true).mean(1) / sd.mean() if False else (np.abs(pred - true) / sd).mean(1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='results/export_for_plots/supplement')
    a = ap.parse_args()
    device = torch.device('cuda')
    run = 'results/runs/iter23_mpoor3'
    model, metrics, ck = build_from_run(run, device)
    gate = model.base                       # XFeHead(ArtifactGate(TimeXer)) -> .base is ArtifactGate
    g_orig = gate.gate.data.clone()
    t_orig = gate.log_t.data.clone()
    g = torch.sigmoid(g_orig)
    gg = 1.0 - gate.mask * (1 - g)          # per-pixel gate value
    t = t_orig.exp()

    meta = dm.load_meta('test')
    X = dm.stage_flux_to_device('test', device)          # raw flux (N, 3450)
    snrg = np.asarray(meta['snrg'], float)
    sd = dm.train_label_stats()[1]
    true = meta['labels']
    N = X.shape[0]

    # ---- extreme rows: red-edge peak > learned t
    red = X[:, 3417:3447].abs().amax(1)
    peak = red.cpu().numpy()
    extreme = np.where(peak > t.item())[0]
    rng = np.random.default_rng(0)
    bins = [(0, 12), (12, 30), (30, 60), (60, 120), (120, 10**9)]
    normal = np.setdiff1d(np.arange(N), extreme)
    sel_norm = []
    for lo, hi in bins:
        c = normal[(snrg[normal] >= lo) & (snrg[normal] < hi)]
        k = int(round(500 * len(c) / len(normal)))
        sel_norm.append(rng.choice(c, size=min(k, len(c)), replace=False))
    sel_norm = np.concatenate(sel_norm)
    sel = np.concatenate([extreme, sel_norm])
    print(f'[gate] extreme {len(extreme)} + stratified {len(sel_norm)} = {len(sel)} rows')

    # gated spectrum for (c) cov recomputation
    soft = t * torch.tanh(X / t)
    Xg = gg * X + (1 - gg) * soft
    Xg = torch.where(gate.mask.bool(), Xg, X)

    Cov_raw = make_cov(X, snrg, metrics['cov_stats'])
    Cov_gated = make_cov(Xg, snrg, metrics['cov_stats'])

    lmean, lstd = dm.train_label_stats()
    def predict(cov):
        outs = []
        with torch.no_grad():
            for i in range(0, N, 2048):
                mu, var = model(X[i:i+2048], cov[i:i+2048])
                outs.append(mu.float().cpu().numpy())
        return np.concatenate(outs) * lstd + lmean

    # (a) original
    gate.gate.data, gate.log_t.data = g_orig, t_orig
    p_a = predict(Cov_raw)
    # (b) identity gate, keep cov
    gate.gate.data = torch.full_like(g_orig, 20.0)
    p_b = predict(Cov_raw)
    # (c) identity gate, cov recomputed from gated spectrum
    p_c = predict(Cov_gated)
    gate.gate.data, gate.log_t.data = g_orig, t_orig   # restore

    e_a, e_b, e_c = (row_err(p, true, sd) for p in (p_a, p_b, p_c))
    rows = []
    for i in sel:
        rows.append(dict(
            row_index=int(i), object_group=int(meta['object_group'][i]) if str(meta['object_group'][i]).isdigit() else str(meta['object_group'][i]),
            snrg=float(snrg[i]), red_edge_peak=float(peak[i]),
            composite_err_orig=float(e_a[i]),
            composite_err_id_keepcov=float(e_b[i]),
            composite_err_id_recompcov=float(e_c[i]),
            delta_mae_19=float((((np.abs(p_b[i] - true[i]) - np.abs(p_a[i] - true[i])) / sd).mean())),  # signed mean per-param |err|/sd change, (id_keepcov)-(orig)
            is_extreme=bool(i in set(extreme.tolist()))))
    pd.DataFrame(rows).to_csv(f'{a.out}/gate_ablation_test.csv', index=False)
    print(f'[gate] wrote gate_ablation_test.csv')
    em = np.array([r['composite_err_orig'] for r in rows if r['is_extreme']])
    eb = np.array([r['composite_err_id_keepcov'] for r in rows if r['is_extreme']])
    ec = np.array([r['composite_err_id_recompcov'] for r in rows if r['is_extreme']])
    print(f'[gate] extreme rows (n={len(em)}): orig {em.mean():.4f} | id_keepcov {eb.mean():.4f} | id_recompcov {ec.mean():.4f}')
    nm = np.array([r['composite_err_orig'] for r in rows if not r['is_extreme']])
    nb = np.array([r['composite_err_id_keepcov'] for r in rows if not r['is_extreme']])
    nc = np.array([r['composite_err_id_recompcov'] for r in rows if not r['is_extreme']])
    print(f'[gate] normal  rows (n={len(nm)}): orig {nm.mean():.4f} | id_keepcov {nb.mean():.4f} | id_recompcov {nc.mean():.4f}')

    # ---------------- attention maps ----------------
    order = np.argsort(-peak)
    ex50 = order[:50]
    hi = rng.choice(np.where(snrg >= 120)[0], size=50, replace=False)
    lo = rng.choice(np.where(snrg < 12)[0], size=50, replace=False)
    asel = np.concatenate([ex50, hi, lo])
    cat = ['extreme_red']*50 + ['high_snr']*50 + ['low_snr']*50
    print(f'[attn] samples: {len(asel)}')

    inner = gate.base                                   # TimeXerNet
    L = len(inner.layers)
    cross_acc = [[] for _ in range(L)]   # per layer, list over batches
    self_acc = [[] for _ in range(L)]
    with torch.no_grad():
        for i in range(0, len(asel), 25):
            ids = torch.as_tensor(asel[i:i+25], device=device)
            x = X[ids]
            cov = Cov_raw[ids]
            xp = inner.pad(x.unsqueeze(1))[:, 0]
            p = xp.unfold(-1, inner.patch_len, inner.patch_len)
            B = p.shape[0]
            h = inner.value_embedding(p) + inner.pos[:, :inner.n_patch]
            h = torch.cat([h, inner.glb_token.expand(B, -1, -1)], dim=1)
            ex = inner.ex_embed(cov.unsqueeze(-1)) + inner.ex_pos
            for li, lyr in enumerate(inner.layers):
                aw = lyr.self_attn(h, h, h, need_weights=True, average_attn_weights=True)[1]
                self_acc[li].append(aw[:, -1, :].cpu().numpy())    # global row over patches+global
                hh = h + lyr.drop(lyr.self_attn(h, h, h, need_weights=False)[0])
                hh = lyr.n1(hh)
                glb = hh[:, -1:]
                cw = lyr.cross_attn(glb, ex, ex, need_weights=True, average_attn_weights=True)[1]
                cross_acc[li].append(cw[:, 0, :].cpu().numpy())    # global -> 6 covariates
                glb = glb + lyr.drop(lyr.cross_attn(glb, ex, ex, need_weights=False)[0])
                hh = torch.cat([hh[:, :-1], lyr.n2(glb)], dim=1)
                h = lyr.n3(hh + lyr.ffn(hh))
    cross = np.stack([np.concatenate(c) for c in cross_acc])   # (L, S, 6)
    selfw = np.stack([np.concatenate(c) for c in self_acc])    # (L, S, N+1)
    np.savez(f'{a.out}/attention_maps.npz',
             cross_attn=cross, self_attn_global_row=selfw,
             sample_rows=asel, sample_category=np.array(cat),
             snrg=snrg[asel], red_edge_peak=peak[asel],
             n_patch=inner.n_patch, n_cov=6, depth=cross.shape[0])
    print(f'[attn] wrote attention_maps.npz  cross {cross.shape} self {selfw.shape}')
    print(f'[attn] cross-attn (global->covariate) mean weights per layer (6 covs):')
    for li in range(L): print('  L%d'%li, cross[li].mean(0).round(4))
    print(f'[attn] self-attn global row: mean entropy = %.3f bits (uniform would be %.2f)' % (
        -(selfw*np.log(np.clip(selfw,1e-12,None))).sum(-1).mean(), np.log2(selfw.shape[-1])))
    print(f'[attn] top-5 attended patches (mean over samples), per layer:')
    for li in range(L):
        top = np.argsort(-selfw[li][:, :-1].mean(0))[:5]
        print('  L%d'%li, top, selfw[li][:, :-1].mean(0)[top].round(3))

if __name__ == '__main__':
    main()
