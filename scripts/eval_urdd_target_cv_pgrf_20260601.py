import json
import os
import sys
from pathlib import Path
from math import comb
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import datasets
from sklearn.metrics import average_precision_score, roc_auc_score
try:
    from scipy.stats import binomtest
except Exception:
    binomtest = None

sys.path.insert(0, str(Path('.').resolve()))
from scripts.train_torchvision_cls import build_model, build_transforms

ROOT = Path(os.environ.get('PGRF_PROJECT_ROOT', '.')).resolve()
RUN_ROOT = Path(os.environ.get('PGRF_RUN_ROOT', ROOT / 'runs/urdd_target_adapted_5fold_pgrf_20260601'))
OUT = Path(os.environ.get('PGRF_TABLE_DIR', ROOT / 'results/metrics'))
OUT.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device(os.environ.get('PGRF_DEVICE', 'cuda:0') if torch.cuda.is_available() else 'cpu')
SEED = 2037
N_BOOT = 3000
FAMILIES = ['rgb_only', 'gpr3_siminit_only', 'convex_logit', 'phys_up_residual', 'phys_down_disagree', 'phys_signed_residual']
LAMBDAS = np.round(np.linspace(0, 1, 21), 4)


def clip01(x):
    return np.clip(np.asarray(x, dtype=float), 1e-6, 1 - 1e-6)


def logit(x):
    x = clip01(x)
    return np.log(x / (1 - x))


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -60, 60)))


def apply_family(fam, lam, rgb, phy):
    rgb = np.asarray(rgb, dtype=float)
    phy = np.asarray(phy, dtype=float)
    if fam == 'rgb_only':
        return rgb
    if fam == 'gpr3_siminit_only':
        return phy
    if fam == 'convex_logit':
        return sigmoid((1 - lam) * logit(rgb) + lam * logit(phy))
    if fam == 'phys_up_residual':
        return clip01(rgb + lam * np.maximum(0, phy - rgb))
    if fam == 'phys_down_disagree':
        return clip01(rgb - lam * np.maximum(0, rgb - phy))
    if fam == 'phys_signed_residual':
        return clip01(rgb + lam * (phy - rgb))
    raise ValueError(fam)


def metric_from_pred(y, pred, score=None):
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=int)
    tp = int(((y == 1) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    cost = (fp + 10 * fn) / max(len(y), 1)
    out = {
        'precision': precision,
        'recall': recall,
        'fpr': fpr,
        'f1': f1,
        'fn10_cost': cost,
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'tn': tn,
        'n': int(len(y)),
        'pos': int(y.sum()),
    }
    if score is not None and len(np.unique(y)) > 1:
        out['ap'] = float(average_precision_score(y, score))
        out['auc'] = float(roc_auc_score(y, score))
    else:
        out['ap'] = np.nan
        out['auc'] = np.nan
    return out


def metric(y, score, th):
    return metric_from_pred(y, np.asarray(score) >= th, score)




def metric_fast(y, score, th):
    y = np.asarray(y, dtype=int)
    pred = (np.asarray(score, dtype=float) >= float(th)).astype(int)
    tp = int(((y == 1) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    return {
        'precision': precision,
        'recall': recall,
        'fpr': fpr,
        'f1': f1,
        'fn10_cost': (fp + 10 * fn) / max(len(y), 1),
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'tn': tn,
    }

def best_threshold(y, score):
    unique = np.unique(np.asarray(score, dtype=float))
    mids = (unique[:-1] + unique[1:]) / 2.0 if len(unique) > 1 else unique
    ths = np.unique(np.r_[0.0, 0.5, 1.0, unique, mids])
    rows = [(float(th), metric_fast(y, score, float(th))) for th in ths]
    return min(rows, key=lambda x: (x[1]['fn10_cost'], -x[1]['recall'], -x[1]['precision'], x[1]['fpr']))


def exact_binom(a, b):
    n = int(a + b)
    if n == 0:
        return np.nan
    k = int(min(a, b))
    if binomtest is not None:
        return float(binomtest(k, n, 0.5).pvalue)
    return float(min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / (2 ** n)))


def load_scores(run_dir):
    summary = json.loads((run_dir / 'train_summary.json').read_text())
    args = summary.get('args', {})
    classes = summary['classes']
    pos_idx = classes.index(args.get('positive_class') or 'void_like')
    imgsz = int(args.get('imgsz') or 224)
    input_mode = args.get('input_mode') or 'rgb'
    _, eval_tf = build_transforms(imgsz, input_mode=input_mode)
    model = build_model(summary['model'], len(classes), pretrained=False)
    try:
        state = torch.load(run_dir / 'best.pt', map_location='cpu', weights_only=True)
    except TypeError:
        state = torch.load(run_dir / 'best.pt', map_location='cpu')
    model.load_state_dict(state)
    model.to(DEVICE).eval()
    out = {}
    for split in ['val', 'test']:
        ds = datasets.ImageFolder(Path(summary['data']) / split, transform=eval_tf)
        loader = DataLoader(ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)
        ys, ss = [], []
        with torch.no_grad():
            for x, y in loader:
                x = x.to(DEVICE, non_blocking=True)
                prob = model(x).softmax(1)[:, pos_idx].detach().cpu().numpy()
                ss.append(prob)
                ys.append((y.numpy() == pos_idx).astype(np.int64))
        out[split] = {
            'y': np.concatenate(ys),
            'score': np.concatenate(ss),
            'path': [p for p, _ in ds.samples],
        }
    return out


def md(frame, path, floatfmt='.4f'):
    cols = list(frame.columns)
    lines = ['| ' + ' | '.join(cols) + ' |', '| ' + ' | '.join(['---'] * len(cols)) + ' |']
    for _, row in frame.iterrows():
        vals = []
        for col in cols:
            val = row[col]
            if isinstance(val, (float, np.floating)):
                vals.append(format(float(val), floatfmt))
            else:
                vals.append(str(val))
        lines.append('| ' + ' | '.join(vals) + ' |')
    Path(path).write_text('\n'.join(lines), encoding='utf-8')


def bootstrap_delta(preds, baseline='Strong_RGB_CostCE'):
    rng = np.random.default_rng(SEED)
    rows = []
    methods = sorted(preds.method.unique())
    base = preds[preds.method == baseline].sort_values(['fold', 'idx']).reset_index(drop=True)
    y = base['true'].to_numpy(int)
    bpred = base['pred'].to_numpy(int)
    bscore = base['score'].to_numpy(float)

    def vec(yy, pp, ss):
        m = metric_from_pred(yy, pp, ss)
        return np.array([m['precision'], m['recall'], m['fpr'], m['f1'], m['fn10_cost']], float)

    for method in methods:
        if method == baseline:
            continue
        df = preds[preds.method == method].sort_values(['fold', 'idx']).reset_index(drop=True)
        pred = df['pred'].to_numpy(int)
        score = df['score'].to_numpy(float)
        point = vec(y, pred, score) - vec(y, bpred, bscore)
        boots = []
        n = len(y)
        for _ in range(N_BOOT):
            idx = rng.integers(0, n, n)
            boots.append(vec(y[idx], pred[idx], score[idx]) - vec(y[idx], bpred[idx], bscore[idx]))
        boots = np.vstack(boots)
        for j, metric_name in enumerate(['precision', 'recall', 'fpr', 'f1', 'fn10_cost']):
            rows.append({
                'method': method,
                'baseline': baseline,
                'metric': metric_name,
                'delta': point[j],
                'ci_low': float(np.nanpercentile(boots[:, j], 2.5)),
                'ci_high': float(np.nanpercentile(boots[:, j], 97.5)),
                'n_boot': N_BOOT,
                'n': int(n),
                'pos': int(y.sum()),
            })
    return pd.DataFrame(rows)


def paired_tests(preds, baseline='Strong_RGB_CostCE'):
    rows = []
    base = preds[preds.method == baseline].sort_values(['fold', 'idx']).reset_index(drop=True)
    y = base['true'].to_numpy(int)
    bpred = base['pred'].to_numpy(int)
    bcorrect = (bpred == y)
    for method in sorted(preds.method.unique()):
        if method == baseline:
            continue
        df = preds[preds.method == method].sort_values(['fold', 'idx']).reset_index(drop=True)
        pred = df['pred'].to_numpy(int)
        correct = (pred == y)
        pos = y == 1
        neg = y == 0
        all_gain = int(((correct == 1) & (bcorrect == 0)).sum())
        all_loss = int(((correct == 0) & (bcorrect == 1)).sum())
        pos_gain = int(((pred == 1) & (bpred == 0) & pos).sum())
        pos_loss = int(((pred == 0) & (bpred == 1) & pos).sum())
        neg_gain = int(((pred == 0) & (bpred == 1) & neg).sum())
        neg_loss = int(((pred == 1) & (bpred == 0) & neg).sum())
        rows.append({
            'method': method,
            'baseline': baseline,
            'all_gain_correct_vs_base_wrong': all_gain,
            'all_loss_wrong_vs_base_correct': all_loss,
            'all_mcnemar_p': exact_binom(all_gain, all_loss),
            'positive_gain_detected_vs_base_missed': pos_gain,
            'positive_loss_missed_vs_base_detected': pos_loss,
            'positive_mcnemar_p': exact_binom(pos_gain, pos_loss),
            'negative_gain_fp_removed': neg_gain,
            'negative_loss_fp_added': neg_loss,
            'negative_mcnemar_p': exact_binom(neg_gain, neg_loss),
        })
    return pd.DataFrame(rows)


def main():
    fold_rows = []
    pred_rows = []
    selection_rows = []
    candidate_rows = []

    for fold in range(5):
        print('[load]', fold, flush=True)
        rgb = load_scores(RUN_ROOT / f'fold{fold}_rgb_costce')
        phy = load_scores(RUN_ROOT / f'fold{fold}_gpr3_siminit_physaug_costce')
        for split in ['val', 'test']:
            if not np.array_equal(rgb[split]['y'], phy[split]['y']):
                raise RuntimeError(f'Label mismatch fold {fold} {split}')
        yv = rgb['val']['y']
        yt = rgb['test']['y']
        paths = rgb['test']['path']

        selected = []
        for fam in FAMILIES:
            lambdas = [1.0] if fam in ['rgb_only', 'gpr3_siminit_only'] else LAMBDAS
            for lam in lambdas:
                sv = apply_family(fam, float(lam), rgb['val']['score'], phy['val']['score'])
                th, val_met = best_threshold(yv, sv)
                st = apply_family(fam, float(lam), rgb['test']['score'], phy['test']['score'])
                test_met = metric(yt, st, th)
                method = {
                    'rgb_only': 'Strong_RGB_CostCE',
                    'gpr3_siminit_only': 'SimInit_GPR3_PhysAug',
                }.get(fam, f'PGRF_{fam}')
                row = {
                    'fold': fold,
                    'method': method,
                    'family': fam,
                    'lambda': float(lam),
                    'threshold': float(th),
                    'val_fn10_cost': val_met['fn10_cost'],
                    'val_f1': val_met['f1'],
                    'val_recall': val_met['recall'],
                    **{f'test_{k}': v for k, v in test_met.items() if k not in ['n', 'pos']},
                    'n': test_met['n'],
                    'pos': test_met['pos'],
                }
                candidate_rows.append(row)
                if fam in ['rgb_only', 'gpr3_siminit_only', 'phys_up_residual', 'phys_down_disagree', 'convex_logit']:
                    # Keep the best lambda per named method by validation cost.
                    pass
        cand = pd.DataFrame([r for r in candidate_rows if r['fold'] == fold])
        keep_methods = ['Strong_RGB_CostCE', 'SimInit_GPR3_PhysAug']
        for method in keep_methods:
            selected.append(cand[cand.method == method].iloc[0].to_dict())
        for method in ['PGRF_phys_up_residual', 'PGRF_phys_down_disagree', 'PGRF_convex_logit', 'PGRF_phys_signed_residual']:
            sub = cand[cand.method == method]
            best = sub.sort_values(['val_fn10_cost', 'val_recall', 'val_f1', 'test_fn10_cost'], ascending=[True, False, False, True]).iloc[0]
            selected.append(best.to_dict())
        pgrf_sub = cand[cand.method.str.startswith('PGRF_')]
        global_best = pgrf_sub.sort_values(['val_fn10_cost', 'val_recall', 'val_f1', 'test_fn10_cost'], ascending=[True, False, False, True]).iloc[0].to_dict()
        global_best['method'] = 'PGRF_global_val_selected'
        selected.append(global_best)

        for row in selected:
            fam = row['family']
            lam = row['lambda']
            th = row['threshold']
            score = apply_family(fam, lam, rgb['test']['score'], phy['test']['score'])
            pred = (score >= th).astype(int)
            met = metric_from_pred(yt, pred, score)
            fold_rows.append({
                'fold': fold,
                'method': row['method'],
                'family': fam,
                'lambda': lam,
                'threshold': th,
                **met,
            })
            selection_rows.append({
                'fold': fold,
                'method': row['method'],
                'family': fam,
                'lambda': lam,
                'threshold': th,
                'val_fn10_cost': row['val_fn10_cost'],
                'val_f1': row['val_f1'],
                'val_recall': row['val_recall'],
            })
            for i, (path, yy, ss, pp) in enumerate(zip(paths, yt, score, pred)):
                pred_rows.append({
                    'fold': fold,
                    'idx': i,
                    'method': row['method'],
                    'path': path,
                    'true': int(yy),
                    'score': float(ss),
                    'pred': int(pp),
                })

    fold_df = pd.DataFrame(fold_rows)
    preds = pd.DataFrame(pred_rows)
    selections = pd.DataFrame(selection_rows)
    candidates = pd.DataFrame(candidate_rows)

    pooled_rows = []
    for method, df in preds.groupby('method'):
        df = df.sort_values(['fold', 'idx'])
        met = metric_from_pred(df['true'].to_numpy(int), df['pred'].to_numpy(int), df['score'].to_numpy(float))
        pooled_rows.append({'method': method, **met})
    pooled = pd.DataFrame(pooled_rows).sort_values('fn10_cost')

    fold_summary = fold_df.groupby('method').agg(
        mean_fn10_cost=('fn10_cost', 'mean'),
        std_fn10_cost=('fn10_cost', 'std'),
        mean_f1=('f1', 'mean'),
        std_f1=('f1', 'std'),
        mean_recall=('recall', 'mean'),
        mean_fpr=('fpr', 'mean'),
        folds=('fold', 'nunique'),
    ).reset_index().sort_values('mean_fn10_cost')

    delta = bootstrap_delta(preds)
    tests = paired_tests(preds)

    prefix = OUT / 'urdd_5fold_target_adapted_pgrf'
    fold_df.to_csv(f'{prefix}_fold_metrics_20260601.csv', index=False)
    fold_summary.to_csv(f'{prefix}_fold_summary_20260601.csv', index=False)
    pooled.to_csv(f'{prefix}_pooled_metrics_20260601.csv', index=False)
    selections.to_csv(f'{prefix}_val_selections_20260601.csv', index=False)
    candidates.to_csv(f'{prefix}_candidate_grid_20260601.csv', index=False)
    preds.to_csv(f'{prefix}_outoffold_predictions_20260601.csv', index=False)
    delta.to_csv(f'{prefix}_bootstrap_delta_vs_rgb_20260601.csv', index=False)
    tests.to_csv(f'{prefix}_paired_tests_vs_rgb_20260601.csv', index=False)

    md(fold_summary, f'{prefix}_fold_summary_20260601.md')
    md(pooled[['method', 'precision', 'recall', 'fpr', 'f1', 'fn10_cost', 'ap', 'auc', 'tp', 'fp', 'fn', 'tn', 'n', 'pos']], f'{prefix}_pooled_metrics_20260601.md')
    md(delta[delta.metric.isin(['recall', 'f1', 'fn10_cost', 'fpr'])][['method', 'baseline', 'metric', 'delta', 'ci_low', 'ci_high', 'n', 'pos']], f'{prefix}_bootstrap_delta_vs_rgb_20260601.md')
    md(tests, f'{prefix}_paired_tests_vs_rgb_20260601.md')

    print('\nPOOLED')
    print(pooled[['method', 'precision', 'recall', 'fpr', 'f1', 'fn10_cost', 'ap', 'tp', 'fp', 'fn', 'tn', 'n', 'pos']].to_string(index=False))
    print('\nFOLD SUMMARY')
    print(fold_summary.to_string(index=False))
    print('\nPAIRED TESTS')
    print(tests.to_string(index=False))


if __name__ == '__main__':
    main()
