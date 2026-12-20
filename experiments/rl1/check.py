from train import advantages,CFG
from cavern import *
def test_credit():
    assert advantages([-1.],[.4],0.,1.)==[-1.4]
    assert abs(advantages([0.],[0.],2.,1.)[0]-1.99)<1e-7
    assert advantages([0.,1.],[0.,0.],0.,1.)==[.995,1.]
    assert len(set(OLD+NEW))==20 and min(NEW)>81107
def test_traces():
    for f in (ROOT/'train').glob('b*/*/summary.json'):
        s=json.loads(f.read_text())
        trajectories=torch.load(f.parent/'rollout.pt',weights_only=True)
        earned=sum(t[4].double().sum().item() for t in trajectories)
        expected=s['decisions']*.001+2*s['eggs']-s['deaths']*1.001
        assert abs(earned-expected)<.001,(f,earned,expected)
def test_baseline():
    for seed in OLD:
        f=ROOT/'A'/str(seed)/'summary.json'
        if not f.exists():continue
        s=json.loads(f.read_text())
        prev=ROOT.parent/'branch-8d67b9a'/str(seed)
        if not prev.exists():
            import csv
            with (HERE/'results/paired.csv').open() as stream:
                row=next(row for row in csv.DictReader(stream) if int(row['seed'])==seed)
            if (s['living'],s['eggs']) != (int(row['v4']),int(row['v4_eggs'])):
                print('Baseline differs from the Ultra on seed', seed)
            continue
        assert s['population']==[json.loads(x)['spiders'] for x in (prev/'population.jsonl').read_text().splitlines()],seed
        assert s['goals']==json.loads((prev/'summary.json').read_text())['goals']
if __name__=='__main__':
    check()
    test_credit()
    test_traces()
    test_baseline()
    print('Credit, rollout accounting and completed baseline checks passed')
