"""dJEPA-1: matched representation training and fixed-feature probes."""
import copy, gzip, json, math, random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from experiments.djepa1.collect import ROOT, SPLITS
from spider_sim.lifecycle_model import (LifecycleModel, FEATURE_NAMES_V3, GOALS,
                                      action_features, ACTION_SIZE, encode_observation)
from spider_sim.meal_target import select_meal
from experiments.train_lifecycle_model import classification

MODES=('imitation','predictive','hybrid')
INITS=(83,137,251)
MASK=[i for i,k in enumerate(FEATURE_NAMES_V3) if k.startswith('previous_intent_')]
EPOCHS=20

def inputs(obs):
    # No recorded teacher goal or teacher's remembered meal preference.
    x=encode_observation(dict(obs,selected_meal=select_meal(obs)), 'v3')
    for i in MASK:x[i]=0.
    return x

def prepare():
    data={}
    assert len(set(sum(SPLITS.values(),[])))==sum(map(len,SPLITS.values()))
    for split,seeds in SPLITS.items():
        sequences=[]
        for seed in seeds:
            d=ROOT/'data'/f'seed-{seed}'
            meta=json.loads((d/'actors.json').read_text())
            histories=defaultdict(list)
            with gzip.open(d/'decisions.jsonl.gz','rt') as stream:
                for line in stream:
                    r=json.loads(line)
                    assert r['seed']==seed and r['split']==split
                    histories[r['actor']].append(r)
            for actor,rows in histories.items():
                turns=[r['turn'] for r in rows]
                assert turns==list(range(turns[0],turns[-1]+1))
                x=torch.tensor([inputs(r['observation']) for r in rows],dtype=torch.float32)
                a=torch.tensor([action_features(r['observation'],r['command']) for r in rows],dtype=torch.float32)
                g=torch.tensor([GOALS.index(r['teacher_goal']) for r in rows])
                death=meta[actor]['death_turn']
                # Forecast current round through t+9. Exclude all late starts equally.
                feed=[r['result'].get('consumed',0)>0 for r in rows]
                future=torch.tensor([[float(death is not None and t<=death<t+10),
                                      float(any(feed[j:j+10]))] if t<=291 else [-1.,-1.]
                                     for j,t in enumerate(turns)])
                sequences.append((x,a,g,future,seed))
        data[split]=sequences
    torch.save(data,ROOT/'dataset.pt')

def blocks(seqs):
    seqs=sorted(seqs,key=lambda s:len(s[0]))
    for start in range(0,len(seqs),32):
        group=seqs[start:start+32]
        lengths=torch.tensor([len(s[0]) for s in group])
        x,a,g,f=[pad_sequence(col,batch_first=True) for col in list(zip(*group))[:4]]
        mask=torch.arange(x.size(1))[None,:]<lengths[:,None]
        seeds=torch.tensor([s[4] for s in group])[:,None].expand_as(mask)
        yield x,a,g,f,mask,seeds

def encode(net,x):
    return net.memory(net.encoder(x))[0]

def prediction_loss(h,target,a,mask,predictor,horizon=1,cutoff=None):
    # All sequences are contiguous and right-padded. Restrict starts to
    # those with a real successor at cutoff, optionally beyond the target.
    if cutoff is None:cutoff=horizon
    if not 1<=horizon<=cutoff:raise ValueError("Invalid horizon or cutoff")
    pairs=mask[:,cutoff:]
    n=pairs.size(1)
    z=h[:,:n][pairs]
    if len(z)<2:return h.sum()*0
    y=target[:,horizon:horizon+n][pairs]
    pred=predictor(torch.cat([z,a[:,:n][pairs]],1))
    match=F.smooth_l1_loss(pred,F.layer_norm(y,(64,)))
    centered=z-z.mean(0)
    cov=centered.T@centered/(len(z)-1)
    spread=F.relu(.35-(cov.diag()+1e-4).sqrt()).mean()
    decor=(cov-torch.diag(cov.diag())).square().sum()/64
    return match+spread+.05*decor

@torch.no_grad()
def features(model,data):
    rows=[]
    for x,a,g,f,mask,seeds in data:
        rows.append((encode(model,x)[mask],g[mask],f[mask],seeds[mask]))
    return tuple(torch.cat(col) for col in zip(*rows))

def metrics(logits,goals,forecast,y):
    cm=torch.bincount(goals*9+logits.argmax(1),minlength=81).view(9,9)
    scores=classification(cm)
    result=dict(n=len(goals),accuracy=scores['accuracy'],f1=scores['macro_f1_present'])
    keep=y[:,0]>=0
    for j,k in enumerate(('death','feed')):
        true=y[keep,j]
        p=forecast[keep,j]
        result[k+'_brier']=float((true-p).square().mean())
        result[k+'_rate']=float(true.mean())
        rank=true[p.argsort(descending=True)]
        result[k+'_ap']=float(((rank.cumsum(0)/torch.arange(1,len(rank)+1))*rank).sum()/rank.sum()) if rank.sum() else None
    return result

def probes(net,data,weights):
    values={k:features(net,v) for k,v in data.items()}
    x,g,y,_=values['train']
    mu=x.mean(0)
    sd=x.std(0).clamp_min(1e-5)
    z=(x-mu)/sd
    probe=nn.Linear(64,11)
    nn.init.zeros_(probe.weight)
    nn.init.zeros_(probe.bias)
    optim=torch.optim.AdamW(probe.parameters(),lr=.025)
    valid=y[:,0]>=0
    for _ in range(160):
        pred=probe(z)
        loss=F.cross_entropy(pred[:,:9],g,weight=weights)+F.binary_cross_entropy_with_logits(pred[valid,9:],y[valid])
        optim.zero_grad()
        loss.backward()
        optim.step()
    with torch.no_grad():
        s=torch.linalg.svdvals(x-mu).square()
        p=s/s.sum().clamp_min(1e-12)
        results=dict(rank=float((-(p*p.clamp_min(1e-12).log()).sum()).exp()),mean_sd=float(x.std(0).mean()))
        for k,(h,g,y,seeds) in values.items():
            pred=probe((h-mu)/sd)
            scores=pred[:,:9]
            forecast=pred[:,9:].sigmoid()
            results[k]=metrics(scores,g,forecast,y)
            if k=='test':
                results['by_seed']={str(int(i)):metrics(scores[seeds==i],g[seeds==i],forecast[seeds==i],y[seeds==i]) for i in seeds.unique()}
    return results,dict(probe=probe.state_dict(),mu=mu,sd=sd)

def train(job, *, horizon=1, cutoff=None, output=ROOT):
    mode,seed=job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng=random.Random(seed)
    data={k:list(blocks(v)) for k,v in torch.load(ROOT/'dataset.pt',weights_only=True).items()}
    model=LifecycleModel(feature_version='v3')
    target=copy.deepcopy(model).requires_grad_(False)
    predictor=nn.Sequential(nn.Linear(64+ACTION_SIZE,128),nn.ReLU(),nn.Linear(128,64))
    optim=torch.optim.AdamW(list(model.parameters())+list(predictor.parameters()),lr=.002)
    labels=torch.cat([g[m] for _,_,g,_,m,_ in data['train']])
    weights=labels.bincount(minlength=9).float().clamp_min(1).rsqrt()
    for epoch in range(EPOCHS):
        order=list(range(len(data['train'])))
        rng.shuffle(order)
        for idx in order:
            x,a,g,_,mask,_=data['train'][idx]
            h=encode(model,x)
            loss=0.
            if mode!='predictive':
                loss=F.cross_entropy(model.actor(h[mask]),g[mask],weight=weights)
            if mode!='imitation':
                with torch.no_grad():t=encode(target,x)
                loss=loss+prediction_loss(h,t,a,mask,predictor,horizon,cutoff)
            optim.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(list(model.parameters())+list(predictor.parameters()),5.)
            optim.step()
            if mode!='imitation':
                with torch.no_grad():
                    for dst,src in zip(target.parameters(),model.parameters()):dst.lerp_(src,.02)
    model.eval().requires_grad_(False)
    results,state=probes(model,data,weights)
    out=output/f'{mode}-{seed}'
    out.mkdir()
    torch.save(dict(encoder=model.encoder.state_dict(),memory=model.memory.state_dict(),
                    predictor=predictor.state_dict() if mode!='imitation' else None,**state),out/'probe.pt')
    (out/'metrics.json').write_text(json.dumps(results,indent=2,allow_nan=False))
    print(mode,seed,results['test'],results['rank'],flush=True)

if __name__=='__main__':
    torch.set_num_threads(1)
    prepare()
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(train,[(m,s) for s in INITS for m in MODES]))
