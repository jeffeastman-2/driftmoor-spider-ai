"""Generate 30 independent cavern trajectories with the v4 pursuit motor."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import os, json, hashlib
from experiments.collect_lifecycle_experience import collect_one
from spider_sim.runtime import game_root

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('DJEPA_OUT',HERE/'runs')).resolve()
MOTOR=HERE.parents[1]/'models/original-v4/spider.pt'
SPLITS=dict(train=list(range(32001,32017)),validation=list(range(32017,32021)),test=list(range(32021,32031)))

if __name__=='__main__':
    out=ROOT/'data'
    out.mkdir(parents=True,exist_ok=True)
    spec=dict(splits=SPLITS,turns=300,motor=hashlib.sha256(MOTOR.read_bytes()).hexdigest(),engine=game_root().name)
    dest=out/'manifest.json'
    if dest.exists() and json.loads(dest.read_text())!=spec:raise ValueError('Use a fresh DJEPA_OUT')
    dest.write_text(json.dumps(spec,indent=2))
    with ProcessPoolExecutor(8) as pool:
        jobs=[pool.submit(collect_one,out/f'seed-{s}',MOTOR,s,300,k,True) for k,v in SPLITS.items() for s in v]
        for j in as_completed(jobs):
            d=j.result()
            print(d['seed'],d['decisions'],flush=True)
