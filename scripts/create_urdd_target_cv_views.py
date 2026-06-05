from pathlib import Path
import csv
import json
import os
import shutil
from collections import Counter, defaultdict
import random

ROOT = Path(os.environ.get('PGRF_PROJECT_ROOT', '.')).resolve()
OUT_ROOT = ROOT / os.environ.get('PGRF_VIEW_ROOT', 'datasets/GPR_void_like_binary_views')
TIGPR = OUT_ROOT / 'tigpr_void_like_binary_block_seed2037'
UTILITY_SAFE = OUT_ROOT / 'utility_void_like_binary_safe_aug_seed2037'
URDD = OUT_ROOT / 'urdd_void_like_binary_cls0_seed2037'
OUT_PREFIX = OUT_ROOT / 'urdd_target_adapted_5fold_seed2037'
LABELS = ['non_void', 'void_like']
SEED = 2037
N_FOLDS = 5
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


def safe(text):
    return ''.join(ch if ch.isalnum() or ch in '._-' else '_' for ch in str(text))


def image_files(path):
    return sorted(p for p in path.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def link_or_copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        dst.symlink_to(src.resolve())
        return 'symlink'
    except OSError:
        shutil.copy2(src, dst)
        return 'copy'


def read_manifest(path):
    rows = []
    with (path / 'manifest.csv').open(newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def add_source_tree(view, rows, modes, src_root, src_split, dst_split, source):
    for label in LABELS:
        for src in image_files(src_root / src_split / label):
            dst = view / dst_split / label / f'{source}__{safe(src_split)}__{safe(src.name)}'
            mode = link_or_copy(src, dst)
            modes[mode] += 1
            rows.append({
                'split': dst_split,
                'label': label,
                'source': source,
                'group': src_split,
                'source_path': str(src.resolve()),
                'dataset_path': str(dst.relative_to(view)),
                'fold': '',
            })


def add_manifest_row(view, rows, modes, row, dst_split, fold):
    src = Path(row['source_path'])
    label = row['label']
    group = row.get('group', '')
    dst = view / dst_split / label / f'urdd__fold{fold}__{safe(group)}__{safe(src.name)}'
    mode = link_or_copy(src, dst)
    modes[mode] += 1
    rows.append({
        'split': dst_split,
        'label': label,
        'source': 'urdd',
        'group': group,
        'source_path': str(src.resolve()),
        'dataset_path': str(dst.relative_to(view)),
        'fold': int(fold),
    })


def write_manifest(view, rows, modes, extra):
    counts = Counter((r['split'], r['label']) for r in rows)
    source_counts = Counter((r['split'], r['source']) for r in rows)
    fold_counts = Counter((r['split'], str(r.get('fold', '')), r['label']) for r in rows if r['source'] == 'urdd')
    with (view / 'manifest.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['split', 'label', 'source', 'group', 'source_path', 'dataset_path', 'fold'])
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        'view_root': str(view.resolve()),
        'num_images': len(rows),
        'classes': LABELS,
        'counts': {split: {label: counts[(split, label)] for label in LABELS} for split in ['train', 'val', 'test']},
        'source_counts': {'|'.join(k): v for k, v in sorted(source_counts.items())},
        'urdd_fold_counts': {'|'.join(k): v for k, v in sorted(fold_counts.items())},
        'copy_modes': dict(modes),
    }
    summary.update(extra)
    (view / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary


def make_group_balanced_folds(urdd_rows):
    grouped = defaultdict(list)
    rng = random.Random(SEED)
    for row in urdd_rows:
        key = (row['label'], row.get('group', ''))
        grouped[key].append(row)
    folds = [[] for _ in range(N_FOLDS)]
    for key in sorted(grouped):
        items = grouped[key]
        rng.shuffle(items)
        for i, row in enumerate(items):
            folds[i % N_FOLDS].append(row)
    return folds


def main():
    urdd_rows = read_manifest(URDD)
    # Use every original URDD sample once across the five held-out test folds.
    # The source_path key avoids counting symlinked copies more than once.
    unique = {}
    for row in urdd_rows:
        unique[row['source_path']] = row
    urdd_rows = list(unique.values())
    folds = make_group_balanced_folds(urdd_rows)
    all_summaries = {}
    assignment_rows = []

    for fold_idx in range(N_FOLDS):
        view = Path(f'{OUT_PREFIX}_fold{fold_idx}')
        if view.exists():
            shutil.rmtree(view)
        rows = []
        modes = Counter()

        add_source_tree(view, rows, modes, TIGPR, 'train', 'train', 'tigpr')
        add_source_tree(view, rows, modes, TIGPR, 'val', 'val', 'tigpr')
        add_source_tree(view, rows, modes, UTILITY_SAFE, 'train', 'train', 'utility_safe')
        add_source_tree(view, rows, modes, UTILITY_SAFE, 'val', 'val', 'utility_safe')

        test_fold = fold_idx
        val_fold = (fold_idx + 1) % N_FOLDS
        for src_fold, fold_rows in enumerate(folds):
            if src_fold == test_fold:
                dst_split = 'test'
            elif src_fold == val_fold:
                dst_split = 'val'
            else:
                dst_split = 'train'
            for row in fold_rows:
                add_manifest_row(view, rows, modes, row, dst_split, src_fold)
                assignment_rows.append({
                    'outer_fold': fold_idx,
                    'urdd_fold': src_fold,
                    'assigned_split': dst_split,
                    'label': row['label'],
                    'group': row.get('group', ''),
                    'source_path': row['source_path'],
                })

        all_summaries[f'fold{fold_idx}'] = write_manifest(
            view,
            rows,
            modes,
            {
                'protocol': 'target-adapted URDD 5-fold external CV',
                'test_fold': test_fold,
                'target_validation_fold': val_fold,
                'target_train_folds': [i for i in range(N_FOLDS) if i not in (test_fold, val_fold)],
                'strict_note': 'URDD target train/val/test are disjoint; every URDD source image appears in test in exactly one outer fold.',
            },
        )

    assignment_path = OUT_ROOT / 'urdd_target_adapted_5fold_seed2037_assignments.csv'
    with assignment_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['outer_fold', 'urdd_fold', 'assigned_split', 'label', 'group', 'source_path'])
        writer.writeheader()
        writer.writerows(assignment_rows)

    summary_path = OUT_ROOT / 'urdd_target_adapted_5fold_seed2037_summary.json'
    payload = {
        'n_folds': N_FOLDS,
        'seed': SEED,
        'urdd_unique_images': len(urdd_rows),
        'assignment_csv': str(assignment_path),
        'folds': all_summaries,
    }
    summary_path.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(json.dumps(payload, indent=2))


if __name__ == '__main__':
    main()
