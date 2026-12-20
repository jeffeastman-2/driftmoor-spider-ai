"""Compare direct latent prediction horizons with natural and matched start masks."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import argparse
import hashlib
import json
import os
import torch
from experiments.djepa1 import fit, live

OUT=Path(os.environ.get('DJEPA1B_OUT',Path(__file__).parent/'runs')).resolve()
HORIZONS=(1,5,10,25)
MODES=('predictive','hybrid')

def configs():
    # At 25 turns the natural and matched masks coincide.
    for cutoff in (None,25):
        for horizon in HORIZONS:
            if horizon==cutoff:continue
            for mode in MODES:
                for init in fit.INITS:
                    yield (horizon,cutoff,mode,init)

def folder(horizon,cutoff):
    return OUT/('matched' if cutoff else 'natural')/str(horizon)

def fit_one(config):
    h,c,m,i=config
    root=folder(h,c)
    root.mkdir(parents=True,exist_ok=True)
    if not (root/f'{m}-{i}'/'metrics.json').exists():
        fit.train((m,i),horizon=h,cutoff=c,output=root)
    return config

def play(job):
    (h,c,m,i),seed=job
    return h,c,live.trial((m,i,seed),root=folder(h,c))

def manifest():
    path=fit.ROOT/'dataset.pt'
    data=torch.load(path,weights_only=True)
    counts={}
    for split,seqs in data.items():
        assert {s[-1] for s in seqs}==set(fit.SPLITS[split])
        lengths=[len(s[0]) for s in seqs]
        counts[split]={h:sum(max(n-h,0) for n in lengths) for h in (0,*HORIZONS)}
    spec=dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),pairs=counts,
              epochs=fit.EPOCHS,inits=fit.INITS,live_seeds=list(live.SEEDS),turns=live.TURNS,
              motor=hashlib.sha256(live.MOTOR.read_bytes()).hexdigest())
    OUT.mkdir(parents=True,exist_ok=True)
    dest=OUT/'manifest.json'
    raw=json.dumps(spec,indent=2)+'\n'
    if dest.exists() and dest.read_text()!=raw:raise ValueError('Choose a fresh DJEPA1B_OUT')
    dest.write_text(raw)
    print(raw,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=9)
    parser.add_argument('--phase',choices=('fit','live','both'),default='both')
    args=parser.parse_args()
    torch.set_num_threads(1)
    manifest()
    with ProcessPoolExecutor(args.workers) as pool:
        if args.phase!='live':
            for future in as_completed([pool.submit(fit_one,j) for j in configs()]):
                print('trained',future.result(),flush=True)
        if args.phase!='fit':
            for future in as_completed([pool.submit(play,(j,s)) for s in live.SEEDS for j in configs()]):
                print('live',future.result(),flush=True)
