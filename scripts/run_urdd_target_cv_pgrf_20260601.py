from pathlib import Path
import os
import subprocess
import sys
import time
import json

PYTHON = os.environ.get('PYTHON', sys.executable)
DATA_PREFIX = Path(os.environ.get('PGRF_DATA_PREFIX', 'datasets/GPR_void_like_binary_views/urdd_target_adapted_5fold_seed2037'))
OUT = Path(os.environ.get('PGRF_OUT_ROOT', 'runs/urdd_target_adapted_5fold_pgrf_20260601'))
LOG = OUT / 'logs'
LOG.mkdir(parents=True, exist_ok=True)
DEVICE = os.environ.get('PGRF_DEVICE', 'cuda:0')
INIT = os.environ.get(
    'PGRF_SIM_BACKBONE',
    'runs/buffered_simpretrain_gpr3_posaug4_20260524/sim_gpr3_effb0_pretrain/sim_pretrained_backbone.pth'
)


def run_one(name, cmd):
    out_dir = Path(cmd[cmd.index('--out') + 1])
    summary = out_dir / 'train_summary.json'
    if summary.exists():
        print(f'[skip] {name}: {summary} exists', flush=True)
        return 0
    log_path = LOG / f'{name}.log'
    print(f'[start] {name}', flush=True)
    print(' '.join(cmd), flush=True)
    t0 = time.time()
    with log_path.open('w') as lf:
        print(' '.join(cmd), file=lf, flush=True)
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
        while True:
            rc = proc.poll()
            if rc is not None:
                break
            time.sleep(20)
    elapsed = time.time() - t0
    print(f'[done] {name} rc={rc} seconds={elapsed:.1f}', flush=True)
    try:
        tail = subprocess.run(['tail', '-n', '8', str(log_path)], capture_output=True, text=True)
        print(tail.stdout[-1600:], flush=True)
    except Exception as exc:
        print(f'[tail failed] {exc}', flush=True)
    return rc


def main():
    jobs = []
    for fold in range(5):
        data = f'{DATA_PREFIX}_fold{fold}'
        seed = str(2037 + fold)
        base = [
            PYTHON, 'scripts/train_torchvision_cls.py',
            '--data', data,
            '--model', 'efficientnet_b0',
            '--batch', '128',
            '--workers', '8',
            '--seed', seed,
            '--lr', '3e-4',
            '--weight-decay', '1e-4',
            '--pretrained',
            '--selection-metric', 'val_min_expected_cost',
            '--positive-class', 'void_like',
            '--selection-fn-cost', '10',
            '--training-fn-cost', '10',
            '--loss', 'cost_sensitive_ce',
            '--device', DEVICE,
        ]
        rgb_out = OUT / f'fold{fold}_rgb_costce'
        rgb_cmd = base + ['--out', str(rgb_out), '--epochs', '18', '--patience', '5', '--input-mode', 'rgb']
        jobs.append((f'fold{fold}_rgb_costce', rgb_cmd))

        gpr_out = OUT / f'fold{fold}_gpr3_siminit_physaug_costce'
        gpr_cmd = base + [
            '--out', str(gpr_out),
            '--epochs', '20',
            '--patience', '6',
            '--input-mode', 'gpr3',
            '--gpr-physics-aug',
            '--init-weights', INIT,
        ]
        jobs.append((f'fold{fold}_gpr3_siminit_physaug_costce', gpr_cmd))

    manifest = [{'name': name, 'cmd': cmd} for name, cmd in jobs]
    (OUT / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    failures = []
    for name, cmd in jobs:
        rc = run_one(name, cmd)
        if rc != 0:
            failures.append((name, rc))
            break
    if failures:
        print('[failures]', failures, flush=True)
        raise SystemExit(1)
    print('[all done]', flush=True)


if __name__ == '__main__':
    main()
