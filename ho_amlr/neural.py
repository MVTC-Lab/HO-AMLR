"""Original full-batch direct neural training; unchanged training functions."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from types import SimpleNamespace
import random,time
import numpy as np
import pandas as pd
import torch
from .vendor.lstm import Model as LSTM
from .vendor.itransformer.iTransformer import Model as InvertedTransformer
SEEDS=[2021,2022,2023,2024,2025]
MAX_EPOCHS=150
PATIENCE=15
def configuration(name):
    return SimpleNamespace(seq_len=96,pred_len=1,enc_in=5,d_model=32,e_layers=1 if name=='LSTM' else 2,
        dropout=.1,output_attention=False,use_norm=True,embed='timeF',freq='d',class_strategy='projection',
        factor=5,n_heads=4,d_ff=64,activation='gelu')


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False


def net(name,device):return (LSTM if name=='LSTM' else InvertedTransformer)(configuration(name)).to(device)


def calibration_masks(d):
    va=d['split']=='validation';quarters=pd.to_datetime(d['dates']).to_period('Q').astype(str).to_numpy()
    names=list(pd.unique(quarters[va]));n=(len(names)+1)//2
    prefix=va&np.isin(quarters,names[:n]);holdout=va&np.isin(quarters,names[n:])
    assert prefix.sum()>0 and holdout.sum()>0 and d['dates'][prefix][-1]<d['dates'][holdout][0]
    return prefix,holdout,quarters


def preprocess(d,tr):
    x=d['asymmetric'];values=x[tr].reshape(-1,5)
    mean=values.mean(0);scale=values.std(0);scale=np.where(scale>1e-8,scale,1.)
    standardized=((x-mean)/scale).astype(np.float32)
    assert np.isfinite(standardized).all()
    return standardized,mean,scale


def qlike_tensor(log_prediction,y):
    difference=y.double().log()-log_prediction.double()
    return torch.expm1(difference)-difference


def run_fit(d,tr,pm,name,seed,lr,device,epochs=None,tune=False):
    assert d['dates'][tr][-1]<d['dates'][pm][0]
    seed_all(seed);standardized,mean,scale=preprocess(d,tr)
    x=torch.as_tensor(standardized[tr],device=device);xx=torch.as_tensor(standardized[pm],device=device)
    y=torch.as_tensor(d['y'][tr],device=device);yy=torch.as_tensor(d['y'][pm],device=device)
    network=net(name,device);optimizer=torch.optim.Adam(network.parameters(),lr=lr,weight_decay=0.)
    mu,sy=float(mean[0]),float(scale[0]);trace=[];best=float('inf');state=None;bad=0;best_epoch=0
    tick=time.perf_counter()
    def forward(data):return mu+sy*network(data,None,None,None)[:,0,0].double()
    for epoch in range(1,(MAX_EPOCHS if tune else epochs)+1):
        network.train();optimizer.zero_grad(set_to_none=True)
        loss=qlike_tensor(forward(x),y).mean()
        if not torch.isfinite(loss):raise FloatingPointError((name,seed,epoch,'training loss'))
        loss.backward();gradient=torch.nn.utils.clip_grad_norm_(network.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        if tune:
            network.eval()
            with torch.no_grad():validation=float(qlike_tensor(forward(xx),yy).mean())
            assert np.isfinite(validation)
            trace.append(dict(epoch=epoch,train_qlike=float(loss.detach()),validation_qlike=validation,gradient_norm=float(gradient)))
            if validation<best-1e-10:
                best=validation;best_epoch=epoch;bad=0
                state={key:value.detach().cpu().clone() for key,value in network.state_dict().items()}
            else:bad+=1
            if bad>=PATIENCE:break
        elif epoch==1 or epoch%10==0 or epoch==epochs:
            trace.append(dict(epoch=epoch,train_qlike=float(loss.detach()),gradient_norm=float(gradient)))
    if tune:
        assert state is not None;network.load_state_dict(state)
    else:
        best_epoch=epochs;state={key:value.detach().cpu().clone() for key,value in network.state_dict().items()}
    network.eval()
    with torch.no_grad():prediction=forward(xx).exp().cpu().numpy()
    assert np.isfinite(prediction).all() and (prediction>0).all()
    details=dict(seed=seed,learning_rate=lr,best_epoch=best_epoch,stop_epoch=epoch,
        seconds=time.perf_counter()-tick,validation_qlike=best if tune else None,trace=trace,
        parameter_count=sum(p.numel() for p in network.parameters()))
    del network,optimizer,x,xx,y,yy
    return prediction,state,details,mean,scale

