from copy import deepcopy
import pytest
import torch
from spider_sim.feeding import safe_recovery_meal
from spider_sim.lifecycle_model import LifecycleModel,GOALS,feature_names
from spider_sim.pursuit import PursuitModel
from spider_sim.ecology import ecology_round,SPIDER
from experiments.safe_recovery_cases import make_case


def test_visual_and_web_contact_of_same_fellow_spider_is_not_an_unknown_threat():
    o={'self':{'hp_fraction':.2},'contacts':[
        {'track':'fellow','modality':'vision','conspecific':True},
        {'track':'fellow','modality':'web'}],
        'food_in_view':[{'remaining':2.5}]}
    original=deepcopy(o);assert safe_recovery_meal(o) and o==original
    o['contacts'].append({'track':'unknown','modality':'web'})
    assert not safe_recovery_meal(o)


def test_engine_recovery_wraps_eats_and_heals_from_five_hp():
    torch.set_num_threads(1)
    w,ps=make_case(11,0,dict(hp=5,hunger=.875,wrapped=False,distance=4,threat=False),PursuitModel(21))
    goals=[]
    for t in range(8):
        rows=ecology_round(w,ps,t);goals.append(next(r['goal'] for r in rows if r['actor']==SPIDER))
    assert goals[:3]==['wrap']*3 and goals[3:]==['feed']*5
    assert w.config.characters[SPIDER].character.current_hp==10
    assert w.hunger[SPIDER]<.5


def test_fine_tuning_starts_from_prior_weights(tmp_path,monkeypatch):
    from experiments.train_lifecycle_model import train
    from spider_sim.learned_lifecycle import load
    m=LifecycleModel(True,feature_version='v3');prior=tmp_path/'prior.pt'
    torch.save({'state_dict':m.state_dict(),'recurrent':True,'features':feature_names('v3'),'goals':GOALS},prior)
    seq={'x':torch.zeros(2,len(feature_names('v3'))),'y':torch.tensor([0,0]),'seed':11}
    # No-op optimizer makes this a direct check of initialization, not fitting.
    monkeypatch.setattr(torch.optim.AdamW,'step',lambda *a,**k:None)
    train({'train':[seq],'validation':[seq]},tmp_path,True,1,feature_version='v3',initialize=prior)
    restored=load(tmp_path/'gru.pt')
    assert all(torch.equal(v,restored.state_dict()[k]) for k,v in m.state_dict().items())
    with pytest.raises(ValueError,match='same feature version'):
        train({'train':[seq],'validation':[seq]},tmp_path,True,1,feature_version='v2',initialize=prior)
