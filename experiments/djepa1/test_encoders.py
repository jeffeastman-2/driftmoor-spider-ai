import torch
from experiments.djepa1.fit import (MASK,inputs,encode,prediction_loss,nn,
                                    ACTION_SIZE,LifecycleModel)
from experiments.djepa1.live import Readout

def test_private_inputs_ignore_teacher_history():
    a={'self':{'last_goal':'feed'},'selected_meal':{'track':'absent'}}
    b={'self':{'last_goal':'hunt'}}
    assert len(MASK)==9
    assert inputs(a)==inputs(b)
    assert len(inputs(a))==152 and not any(inputs(a)[i] for i in MASK)

def test_ignore_padding_and_terminal_transition():
    torch.manual_seed(42)
    h=torch.randn(2,4,64)
    target=torch.randn_like(h)
    a=torch.randn(2,4,ACTION_SIZE)
    mask=torch.tensor([[True,True,True,True],[True,False,False,False]])
    pred=nn.Linear(64+ACTION_SIZE,64)
    before=prediction_loss(h,target,a,mask,pred)
    a[:,-1]=100
    a[1]=100
    target[1]=100
    assert torch.equal(before,prediction_loss(h,target,a,mask,pred))

def test_frozen_readout_matches_batched_probe(tmp_path):
    torch.manual_seed(13)
    model=LifecycleModel(feature_version='v3')
    probe=nn.Linear(64,11)
    mu=torch.randn(64)
    sd=torch.rand(64)+.1
    file=tmp_path/'probe.pt'
    torch.save(dict(encoder=model.encoder.state_dict(),memory=model.memory.state_dict(),
                    probe=probe.state_dict(),mu=mu,sd=sd),file)
    live=Readout(file)
    x=torch.randn(1,10,152)
    h=None
    outputs=[]
    for frame in x.split(1,dim=1):
        logits,h=live.step(frame,h)
        outputs.append(logits)
    x[:,:,MASK]=0.
    expected=probe((encode(model,x)-mu)/sd)[:,:,:9]
    torch.testing.assert_close(torch.cat(outputs,dim=1),expected)
