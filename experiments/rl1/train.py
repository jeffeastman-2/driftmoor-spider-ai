"""Head-only PPO on fixed GRU states with per-life advantage estimation."""
from collect import batch,ProcessPoolExecutor
from cavern import *
from torch import nn
from torch.nn import functional as F

CFG=dict(gamma=.995,lam=.95,clip=.1,kl_weight=.05,minibatch=512,epochs=3,
         actor_lr=.0001,critic_lr=.0003,seed=4301,temperature=TEMP)
def advantages(rewards,values,bootstrap,lam):
    carry=0.
    backwards=[]
    for r,v in zip(reversed(rewards),reversed(values)):
        carry=r+CFG['gamma']*bootstrap-v+CFG['gamma']*lam*carry
        backwards.append(carry)
        bootstrap=v
    return list(reversed(backwards))

def update(n,net,ref,critic,actor_opt,value_opt):
    out=ROOT/'train'/f'b{n:02d}'
    assert not (out/'update.json').exists()
    paths=[]
    for i in range(8):
        folder=out/str(81000+n*10+i)
        trial=torch.load(folder/'rollout.pt',weights_only=True)
        s=json.loads((folder/'summary.json').read_text())
        assert sum(len(row[1]) for row in trial)==s['decisions']
        paths.extend(trial)
    x=torch.cat([p[1] for p in paths])
    a=torch.cat([p[2] for p in paths])
    old=torch.cat([p[3] for p in paths])
    with torch.no_grad():
        base=(ref.actor(x)/TEMP).log_softmax(-1)
        initial=(net.actor(x)/TEMP).log_softmax(-1)
        error=(initial.gather(1,a[:,None]).flatten()-old).abs().max().item()
        assert error<.0001,error
        values=critic(x).flatten()
        adv=[]
        for _,h,_,_,rewards,turns,next_h in paths:
            assert (turns.diff()==1).all()
            boot=0. if next_h is None else critic(next_h).item()
            v=values[len(adv):len(adv)+len(h)]
            adv.extend(advantages(rewards.tolist(),v.tolist(),boot,CFG['lam'] if n else 1.))
        adv=torch.tensor(adv)
        target=adv+values
        adv=(adv-adv.mean())/(adv.std()+1e-8)
    for epoch in range(CFG['epochs'] if n else 8):
        for i in torch.randperm(len(x)).split(CFG['minibatch']):
            pred=critic(x[i]).flatten()
            loss=F.smooth_l1_loss(pred,target[i])
            value_opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(),.5)
            value_opt.step()
            if n==0:continue
            lp=(net.actor(x[i])/TEMP).log_softmax(-1)
            ratio=(lp.gather(1,a[i,None]).flatten()-old[i]).exp()
            clipped=ratio.clamp(1-CFG['clip'],1+CFG['clip'])
            penalty=F.kl_div(lp,base[i],log_target=True,reduction='batchmean')
            objective=-torch.minimum(ratio*adv[i],clipped*adv[i]).mean()+CFG['kl_weight']*penalty
            actor_opt.zero_grad()
            objective.backward()
            nn.utils.clip_grad_norm_(net.actor.parameters(),.5)
            actor_opt.step()
    with torch.no_grad():
        end=(net.actor(x)/TEMP).log_softmax(-1)
        metrics=dict(batch=n,decisions=len(x),lives=len(paths),logprob_error=error,
                     value_mse_before=float(F.mse_loss(values,target)),
                     value_mse_after=float(F.mse_loss(critic(x).flatten(),target)),
                     original_kl=float(F.kl_div(end,base,log_target=True,reduction='batchmean')),
                     greedy_changes=int((end.argmax(1)!=base.argmax(1)).sum()))
    assert all(math.isfinite(v) for v in metrics.values())
    assert all(torch.equal(v,ref.state_dict()[k]) for k,v in net.state_dict().items() if not k.startswith('actor.'))
    ck=torch.load(ORIG,weights_only=False)
    ck['state_dict']=net.state_dict()
    ck['rl1']=dict(config=CFG,batch=n,parent_sha256=hashlib.sha256((ORIG if n<=1 else out.parent/f'b{n-1:02d}/gru.pt').read_bytes()).hexdigest())
    torch.save(ck,out/'gru.pt')
    torch.save(dict(critic=critic.state_dict(),actor_opt=actor_opt.state_dict(),value_opt=value_opt.state_dict(),rng=torch.get_rng_state()),out/'training.pt')
    (out/'update.json').write_text(json.dumps(metrics,indent=2))
    print(metrics,flush=True)

def main():
    torch.set_num_threads(1)
    torch.manual_seed(CFG['seed'])
    check()
    net=load(ORIG).requires_grad_(False)
    net.actor.requires_grad_(True)
    ref=load(ORIG).requires_grad_(False)
    critic=nn.Sequential(nn.Linear(64,64),nn.Tanh(),nn.Linear(64,1))
    actor_opt=torch.optim.Adam(net.actor.parameters(),lr=CFG['actor_lr'])
    value_opt=torch.optim.Adam(critic.parameters(),lr=CFG['critic_lr'])
    with ProcessPoolExecutor(8) as pool:
        for n in range(11):
            out=ROOT/'train'/f'b{n:02d}'
            if (out/'update.json').exists():
                net.load_state_dict(load(out/'gru.pt').state_dict())
                saved=torch.load(out/'training.pt',weights_only=True)
                critic.load_state_dict(saved['critic'])
                actor_opt.load_state_dict(saved['actor_opt'])
                value_opt.load_state_dict(saved['value_opt'])
                torch.set_rng_state(saved['rng'])
                continue
            batch(pool,n)
            update(n,net,ref,critic,actor_opt,value_opt)
    check()
if __name__=='__main__':main()
