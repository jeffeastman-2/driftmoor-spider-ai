"""Reference controllers and checks on what the predictive objective learned."""
import json
from concurrent.futures import ProcessPoolExecutor
import torch
from torch.nn import functional as F
from experiments.djepa1.fit import (ROOT,INITS,blocks,probes,GOALS,ACTION_SIZE,
                                    LifecycleModel,encode,nn)
from experiments.djepa1.live import SEEDS,trial,Readout

def audit(seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    net=LifecycleModel(feature_version='v3').eval().requires_grad_(False)
    data={k:list(blocks(v)) for k,v in torch.load(ROOT/'dataset.pt',weights_only=True).items()}
    labels=torch.cat([g[m] for _,_,g,_,m,_ in data['train']])
    results,_=probes(net,data,labels.bincount(minlength=len(GOALS)).float().clamp_min(1).rsqrt())
    (ROOT/f'random-{seed}.json').write_text(json.dumps(results,indent=2,allow_nan=False))
    checks={}
    for mode in ['hybrid','predictive']:
        path=ROOT/f'{mode}-{seed}'/'probe.pt'
        model=Readout(path)
        pred=nn.Sequential(nn.Linear(64+ACTION_SIZE,128),nn.ReLU(),nn.Linear(128,64))
        pred.load_state_dict(torch.load(path,weights_only=True)['predictor'])
        with torch.no_grad():
            chunks=[]
            for x,a,g,_,mask,_ in data['test']:
                h=encode(model,x)
                ok=mask[:,1:]
                chunks.append((h[:,:-1][ok],a[:,:-1][ok],h[:,1:][ok]))
            z,actions,target=[torch.cat(c) for c in zip(*chunks)]
            def loss(act):
                return F.smooth_l1_loss(pred(torch.cat([z,act],1)),F.layer_norm(target,(64,))).item()
            rng=torch.Generator().manual_seed(seed)
            checks[mode]=dict(actual=loss(actions),shuffled=sum(loss(actions[torch.randperm(len(z),generator=rng)]) for _ in range(5))/5)
    (ROOT/f'action-{seed}.json').write_text(json.dumps(checks))

if __name__=='__main__':
    with ProcessPoolExecutor(8) as pool:
        tasks=[pool.submit(audit,i) for i in INITS]
        tasks.extend(pool.submit(trial,('v4',0,s)) for s in SEEDS)
        for t in tasks:print(t.result(),flush=True)
