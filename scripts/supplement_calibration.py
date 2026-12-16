"""Task 2: coadd (deployment-mode) sigma calibration, pooled vs visit-stratified.

5-fold CV on valid, at object level; frozen visit bins (1,2,3,4,5,6-9,>=10) and
68%/95% quantile calibration; transfer of the 5-fold-averaged valid scales to
the saved test predictions of the 3 locked seeds. No test tuning: all scale
factors come from valid only. Single process, numpy only (mmap-free; operates
on saved prediction files).
"""
import collections, csv, json, sys
import numpy as np
sys.path.insert(0, '.')
from src import data_mmap as dm

SEEDS = [('iter26_s1', 'iter26_mpoor3_s1'), ('iter23_s2', 'iter23_mpoor3'),
         ('iter27_s3', 'iter27_mpoor3_s3')]
BIN_LABELS = ['1', '2', '3', '4', '5', '6-9', '>=10']

def bin_idx(n):
    if n == 1: return 0
    if n == 2: return 1
    if n == 3: return 2
    if n == 4: return 3
    if n == 5: return 4
    if 6 <= n <= 9: return 5
    return 6

def coadd_by_object(pred, sigma, og, snrg, labels):
    g = collections.defaultdict(list)
    for i, o in enumerate(og):
        g[o].append(i)
    objs = sorted(g.keys()); n = len(objs)
    P = np.zeros((n, 19)); S = np.zeros((n, 19)); L = np.zeros((n, 19)); NO = np.zeros(n, int)
    for k, o in enumerate(objs):
        v = np.asarray(g[o])
        w = np.maximum(snrg[v], 1.0) ** 2; w = w / w.sum()
        P[k] = (pred[v] * w[:, None]).sum(0)
        S[k] = np.sqrt(((sigma[v] ** 2) * (w ** 2)[:, None]).sum(0))
        L[k] = labels[v[0]]
        NO[k] = len(v)
    return np.array(objs, dtype=object), P, S, L, NO

def interval_score(y, mu, sig, z, alpha):
    l, u = mu - z * sig, mu + z * sig
    return (u - l) + (2/alpha) * np.maximum(l - y, 0) + (2/alpha) * np.maximum(y - u, 0)

def fit_scales(z_abs, bins, stratified):
    """z_abs: (n,19) |z|; returns per-param scale (pooled) or per (bin,param)."""
    pooled = np.quantile(z_abs, 0.68, axis=0)
    pooled95 = np.quantile(z_abs, 0.95, axis=0) / 1.96
    if not stratified:
        return pooled, pooled95
    s68 = np.zeros((7, 19)); s95 = np.zeros((7, 19))
    for b in range(7):
        m = bins == b
        if m.sum() >= 50:
            s68[b] = np.quantile(z_abs[m], 0.68, axis=0)
            s95[b] = np.quantile(z_abs[m], 0.95, axis=0) / 1.96
        else:
            s68[b], s95[b] = pooled, pooled95
    return s68, s95

def apply_scales(z_abs, bins, s68, s95):
    n = len(bins)
    if s68.ndim == 1:
        return np.tile(s68, (n, 1)), np.tile(s95, (n, 1))
    return s68[bins], s95[bins]

def eval_fold(zc68, zc95, bins):
    """zc68: (n,19) z after 68-quantile calibration; zc95 after 95-quantile."""
    out = dict(
        cov68=float((np.abs(zc68) <= 1.0).mean()),
        cov95=float((np.abs(zc68) <= 1.96).mean()),
        cov95_cal95=float((np.abs(zc95) <= 1.0).mean()),
        IS68=float(interval_score(0, 0, 1.0, 1.0, 0.32) * 0),  # placeholder
    )
    # interval scores in z-units: y=0, mu=0, sigma = 1 (calibrated) -> width fixed;
    # meaningful version uses calibrated sigma in physical units; compute per param in z units:
    # z_cal = z / s; interval [z-1.0, z+1.0] with observation z... standard: IS with y=z_raw*scale? We use:
    # score on |z| basis: IS(z) for interval [-1,1] (68%) and [-1.96,1.96] (95%)
    def is_sym(z, half, alpha):
        return (2*half) + (2/alpha)*np.maximum(-half - z, 0) + (2/alpha)*np.maximum(z - half, 0)
    out['IS68'] = float(is_sym(zc68, 1.0, 0.32).mean())
    out['IS95'] = float(is_sym(zc68, 1.96, 0.05).mean())
    m = bins == 6
    out['n_ge10'] = int(m.sum())
    out['cov68_ge10'] = float((np.abs(zc68[m]) <= 1.0).mean()) if m.sum() else float('nan')
    out['cov95_ge10'] = float((np.abs(zc68[m]) <= 1.96).mean()) if m.sum() else float('nan')
    out['cov95_ge10_cal95'] = float((np.abs(zc95[m]) <= 1.0).mean()) if m.sum() else float('nan')
    return out

# ---------- valid: 5-fold CV ----------
rows_cv = []
scales_valid = {}   # (slug, method) -> averaged scales
meta = dm.load_meta('valid'); true = meta['labels']
for slug, tag in SEEDS:
    d = np.load(f'results/export_for_plots/supplement/best_valid_preds_{slug}.npz')
    objs, P, S, L, NO = coadd_by_object(d['pred_mu'], d['pred_std'], d['object_group'],
                                        np.asarray(d['snrg'], float), d['true'])
    z = (L - P) / S; za = np.abs(z)
    bins = np.array([bin_idx(k) for k in NO])
    n = len(objs)
    fold = np.arange(n) % 5
    acc = {m: [] for m in ('pooled', 'visit_stratified')}
    hw = {m: {l: [] for l in BIN_LABELS} for m in acc}
    for f in range(5):
        tr, te = fold != f, fold == f
        for method in ('pooled', 'visit_stratified'):
            s68, s95 = fit_scales(za[tr], bins[tr], method == 'visit_stratified')
            a68, a95 = apply_scales(za[te], bins[te], s68, s95)
            m_ = eval_fold(z[te] / a68, z[te] / a95, bins[te])
            m_.update(seed=slug, method=method, fold=f, n_stars=int(te.sum()))
            rows_cv.append(m_)
            acc[method].append(m_)
            for b, lab in enumerate(BIN_LABELS):
                mm = bins[te] == b
                if mm.sum():
                    ref = np.median(s68 if s68.ndim == 1 else s68[b])
                    hw[method][lab].append(np.median(a68[mm]) / max(ref, 1e-9))
        scales_valid.setdefault((slug, 'pooled'), []).append(fit_scales(za[tr], bins[tr], False))
        scales_valid.setdefault((slug, 'visit_stratified'), []).append(fit_scales(za[tr], bins[tr], True))
    for method in acc:
        a = acc[method]
        print(f"[cv] {slug} {method}: oof cov68=%.3f cov95=%.3f IS68=%.3f ge10 cov68=%.3f (n_ge10=%d)" % (
            np.mean([x['cov68'] for x in a]), np.mean([x['cov95'] for x in a]),
            np.mean([x['IS68'] for x in a]), np.mean([x['cov68_ge10'] for x in a]), a[0]['n_ge10']))
    # half-width ratio stratified vs pooled (out-of-fold)
    ratio = np.mean([np.mean(v) for v in hw['visit_stratified'].values()]) / \
            max(np.mean([np.mean(v) for v in hw['pooled'].values()]), 1e-9)
    print(f"[cv] {slug}: median half-width ratio stratified/pooled = {ratio:.3f}")

fp = 'results/export_for_plots/supplement/coadd_calibration_cv.csv'
keys = list(rows_cv[0].keys())
with open(fp, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows_cv)
print(f"wrote {fp} ({len(rows_cv)} rows)")

# ---------- transfer to test ----------
rows_te = []
for slug, tag in SEEDS:
    d = np.load(f'results/runs/{tag}/test_preds.npz')
    meta_t = dm.load_meta('test')
    objs, P, S, L, NO = coadd_by_object(d['pred'], d['sigma'], meta_t['object_group'],
                                        np.asarray(meta_t['snrg'], float), meta_t['labels'])
    z = (L - P) / S; za = np.abs(z)
    bins = np.array([bin_idx(k) for k in NO])
    for method in ('pooled', 'visit_stratified'):
        sc = scales_valid[(slug, method)]
        s68 = np.mean([x[0] for x in sc], axis=0)
        s95 = np.mean([x[1] for x in sc], axis=0)
        a68, a95 = apply_scales(za, bins, s68, s95)
        m_ = eval_fold(z / a68, z / a95, bins)
        m_.update(seed=slug, method=method, n_stars=len(objs))
        rows_te.append(m_)
        print(f"[test] {slug} {method}: cov68=%.3f cov95=%.3f IS68=%.3f ge10 cov68=%.3f (n_ge10=%d)" % (
            m_['cov68'], m_['cov95'], m_['IS68'], m_['cov68_ge10'], m_['n_ge10']))
fp = 'results/export_for_plots/supplement/coadd_calibration_3seed_test.csv'
keys = list(rows_te[0].keys())
with open(fp, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows_te)
print(f"wrote {fp} ({len(rows_te)} rows)")
