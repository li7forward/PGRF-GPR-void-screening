
import os, subprocess, sys
from pathlib import Path

py = os.environ.get('PYTHON', sys.executable)
data_root = Path(os.environ.get('PGRF_DATA_ROOT', 'datasets/GPR_void_like_binary_views_kfold_buffered'))
out_root = Path(os.environ.get('PGRF_OUT_ROOT', 'runs/dual_physics_fusion_20260531'))
out_root.joinpath('logs').mkdir(parents=True, exist_ok=True)
env=os.environ.copy(); env['PYTHONPATH']=env.get('PYTHONPATH', '.:scripts')
sim_phys = os.environ.get(
    'PGRF_SIM_BACKBONE',
    'runs/buffered_simpretrain_gpr3_posaug4_20260524/sim_gpr3_effb0_pretrain/sim_pretrained_backbone.pth'
)
variants=[
  ('dual_costce_noaug', []),
  ('dual_costce_physaug', ['--gpr-physics-aug']),
  ('dual_costce_simphys_physaug', ['--gpr-physics-aug','--phys-init-weights',sim_phys]),
]

def cmd_for(variant, extra, fold, device):
    data=data_root/f'tigpr_binary_void_block5fold_buffer1_fold{fold}'
    out=out_root/f'{variant}_fold{fold}'
    log=out_root/'logs'/f'{variant}_fold{fold}.log'
    cmd=[py,'scripts/train_dual_gpr_physics_fusion_cls.py','--data',str(data),'--out',str(out),'--epochs','30','--imgsz','224','--batch','48','--workers','4','--device',device,'--seed','2037','--lr','0.0002','--weight-decay','0.0001','--patience','8','--pretrained','--loss','cost_sensitive_ce','--training-fn-cost','10','--training-fp-cost','1','--selection-fn-cost','10','--selection-fp-cost','1'] + list(extra)
    return out,log,cmd

def run_batch(batch):
    procs=[]
    for variant,extra,fold,device in batch:
        out,log,cmd=cmd_for(variant,extra,fold,device)
        if (out/'train_summary.json').is_file():
            print(f'[skip] {variant} fold{fold}', flush=True); continue
        out.mkdir(parents=True, exist_ok=True)
        print(f'[train] {variant} fold{fold} on {device}; log={log}', flush=True)
        fh=log.open('w')
        procs.append((variant,fold,log,fh,subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)))
    failed=[]
    for variant,fold,log,fh,p in procs:
        rc=p.wait(); fh.close(); print(f'[done] {variant} fold{fold} rc={rc}', flush=True)
        if rc: failed.append((variant,fold,log,rc))
    if failed:
        for variant,fold,log,rc in failed:
            print(f'--- tail {log} rc={rc} ---', flush=True)
            try: print('\n'.join(log.read_text(errors='replace').splitlines()[-100:]), flush=True)
            except Exception as e: print(e, flush=True)
        sys.exit(1)

for variant, extra in variants:
    print(f'=== variant {variant} ===', flush=True)
    for batch in [[(variant,extra,0,'cuda:0'),(variant,extra,1,'cuda:1')],[(variant,extra,2,'cuda:0'),(variant,extra,3,'cuda:1')],[(variant,extra,4,'cuda:0')]]:
        run_batch(batch)
print('[done] all dual physics fusion variants', flush=True)
