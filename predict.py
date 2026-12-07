"""Predict and export physical water levels and metrics for every mesh node."""
import argparse
from dataclasses import fields
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

from config import Config
from dataset import load_fvcom_data,normalise_data,MultiTyphoonDataset
from metrics import FullGridMetrics,inverse_water_level
from model import GNN,load_gnn_state_dict_compat,inspect_checkpoint_state_dict


def node_metrics(pred,true):
    """Return metrics at every node using all valid target times."""
    error=pred.astype(np.float64)-true
    sse=(error**2).sum(axis=0)
    centered=true.astype(np.float64)-true.mean(axis=0,dtype=np.float64)
    sst=(centered**2).sum(axis=0)
    r2=np.full(sse.shape,np.nan)
    np.divide(sse,sst,out=r2,where=sst>0)
    return pd.DataFrame({'node_index':np.arange(pred.shape[1]),'fvcom_node_id':np.arange(1,pred.shape[1]+1),
                         'n_targets':pred.shape[0],'RMSE_m':np.sqrt(sse/pred.shape[0]),
                         'MAE_m':abs(error).mean(axis=0),'R2':1-r2})


def infer_event(model,cfg,raw,scaler,device):
    """Evaluate all nodes at each valid final-lead target."""
    samples=MultiTyphoonDataset([raw],cfg,mode='test')
    if len(samples)==0:
        raise ValueError(f'No valid windows: {cfg.data_fname}')
    loader=DataLoader(samples,batch_size=1,shuffle=False)
    nnode=raw['zeta'].shape[1]
    pred=np.empty((len(samples),nnode),dtype=np.float32)
    true=np.empty_like(pred)
    origins=np.empty(len(samples),dtype=np.int64)
    accumulator=FullGridMetrics()
    model.eval()
    with torch.no_grad():
        for i,data in enumerate(loader):
            data=data.to(device)
            p=inverse_water_level(model(data.x,data.edge_index).cpu().numpy(),scaler)[:,-1:]
            y=inverse_water_level(data.y.cpu().numpy(),scaler)[:,-1:]
            assert p.shape==(nnode,1)
            accumulator.update(p,y)
            pred[i]=p[:,0];true[i]=y[:,0]
            origins[i]=int(data.t_idx.item())
    return pred,true,origins,accumulator.result()['final_lead']


def parse_args():
    parser=argparse.ArgumentParser(description='Predict all mesh nodes for all test events.')
    parser.add_argument('--model',choices=['tcn_gcn','gru_gcn','lstm_gcn'],default='tcn_gcn')
    parser.add_argument('--horizon',type=int,choices=[1,3,12],default=Config().forward_time)
    parser.add_argument('--run-dir',type=Path)
    parser.add_argument('--device',default='auto')
    return parser.parse_args()


def main():
    args=parse_args()
    root=Path(__file__).resolve().parent
    run=args.run_dir or root/'runs'/f'{args.model}_{args.horizon}h_multistep'
    config_path=run/'experiment_config.json'
    if not config_path.exists():
        raise FileNotFoundError(f'Train this configuration first: {config_path}')
    saved=json.loads(config_path.read_text(encoding='utf-8'))
    portable=Config()
    saved['data_dir']=portable.data_dir;saved['air_press_root_dir']=portable.air_press_root_dir
    allowed={f.name for f in fields(Config)}
    cfg=Config(**{k:v for k,v in saved.items() if k in allowed})
    expected='temporal_conv_gcn' if args.model=='tcn_gcn' else args.model
    actual='temporal_conv_gcn' if cfg.model_name=='tcn_gcn' else cfg.model_name
    if cfg.forward_time!=args.horizon or actual!=expected:
        raise ValueError('Run configuration does not match the requested model and horizon.')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else torch.device(args.device)
    if cfg.normalization=='norm_01':
        with (run/'normalizers_fvcom_train.pkl').open('rb') as f: normalizers=pickle.load(f)
        scaler=normalizers['zeta_normalizer']
    else: normalizers=None;scaler=None
    output=run/'prediction_all_nodes';output.mkdir(exist_ok=True)
    checkpoint_paths={tag:run/f'{args.model}_{tag}_{args.horizon}h.pt' for tag in ('score','valRMSE','peakRMSE')}
    for p in checkpoint_paths.values():
        if not p.exists(): raise FileNotFoundError(p)
    models={}
    for tag,path in checkpoint_paths.items():
        state=torch.load(path,map_location='cpu',weights_only=True)
        info=inspect_checkpoint_state_dict(state,cfg)
        if int(info['output_horizon'])!=args.horizon: raise ValueError('Checkpoint output horizon mismatch.')
        model=GNN(cfg).to(device);load_gnn_state_dict_compat(model,state);model.eval();models[tag]=model
    all_event_metrics=[]
    pooled={tag:FullGridMetrics() for tag in models}
    for filename in cfg.test_files:
        cfg.data_fname=filename
        raw=load_fvcom_data(cfg)
        if normalizers is not None: raw,_=normalise_data(raw,save_path=None,normalizers=normalizers)
        event=filename.split('_')[0]
        for tag,model in models.items():
            pred,true,origins,metrics=infer_event(model,cfg,raw,scaler,device)
            targets=origins+cfg.forward_time
            event_dir=output/event;event_dir.mkdir(exist_ok=True)
            np.savez_compressed(event_dir/f'{tag}_all_nodes.npz',pred_m=pred,true_m=true,
                                node_index=np.arange(pred.shape[1]),fvcom_node_id=np.arange(1,pred.shape[1]+1),
                                t_input_index=origins,t_target_index=targets,
                                target_time=raw['t'][targets],lon=raw['lon'],lat=raw['lat'])
            table=node_metrics(pred,true);table.to_csv(event_dir/f'{tag}_node_metrics.csv',index=False)
            for p,y in zip(pred,true): pooled[tag].update(p[:,None],y[:,None])
            all_event_metrics.append({'event':event,'checkpoint':tag,'forecast_horizon_h':cfg.forward_time,**metrics})
            print(f'{event} {tag}: {pred.shape[0]} target times, {pred.shape[1]} nodes; RMSE={metrics["RMSE_m"]:.6f} m',flush=True)
        pd.DataFrame(all_event_metrics).to_csv(output/'event_metrics.csv',index=False)
    summary={tag:acc.result()['final_lead'] for tag,acc in pooled.items()}
    (output/'pooled_metrics.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')


if __name__=='__main__': main()
