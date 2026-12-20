import pytest
import torch
from torch import nn
from experiments.djepa1.fit import prediction_loss
from experiments.djepa1b.run import configs

def test_reference_and_common_start_masks():
    torch.manual_seed(1)
    x=torch.randn(3,30,64)
    y=torch.randn_like(x)
    a=torch.randn(3,30,24)
    valid=torch.arange(30)[None,:]<torch.tensor([[30],[27],[8]])
    pred=nn.Linear(88,64)
    starts=torch.cat([x[0,:5],x[1,:2]])
    commands=torch.cat([a[0,:5],a[1,:2]])
    for h in [1,5,10,25]:
        seen=[]
        hook=pred.register_forward_pre_hook(lambda mod,args: seen.append(args[0].clone()))
        loss=prediction_loss(x,y,a,valid,pred,h,25)
        hook.remove()
        torch.testing.assert_close(seen[0],torch.cat([starts,commands],1))
        # Retain only the correct targets for the two eligible individuals.
        target=torch.full_like(y,float('nan'))
        target[0,h:h+5]=y[0,h:h+5]
        target[1,h:h+2]=y[1,h:h+2]
        torch.testing.assert_close(loss,prediction_loss(x,target,a,valid,pred,h,25))
    torch.testing.assert_close(prediction_loss(x,y,a,valid,pred),
                               prediction_loss(x,y,a,valid,pred,1,1))

def test_no_reachable_target():
    x=torch.randn(3,7,64,requires_grad=True)
    action=torch.randn(3,7,24)
    mask=torch.ones(3,7,dtype=torch.bool)
    predictor=nn.Linear(88,64)
    loss=prediction_loss(x,x,action,mask,predictor,25)
    loss.backward()
    assert loss.item()==0 and not x.grad.any()
    with pytest.raises(ValueError):
        prediction_loss(x,x,action,mask,predictor,10,5)

def test_only_one_25_turn_group():
    runs=list(configs())
    assert len(runs)==len(set(runs))==42
    assert sum(h==25 for h,_,_,_ in runs)==6
