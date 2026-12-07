"""Verify source/data integrity and run small CPU smoke tests."""
import ast
import copy
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tokenize

import netCDF4 as nc
import numpy as np
import torch

from config import Config
import dataset
from model import GNN, get_total_input_dim
import train as training
from metrics import FullGridMetrics,inverse_water_level
from predict import node_metrics

ROOT=Path(__file__).resolve().parent
CHINESE=re.compile(r'[\u4e00-\u9fff]')

def main():
    torch.set_num_threads(2)
    cfg=Config()
    assert cfg.model_name=='temporal_conv_gcn'
    assert cfg.forward_time==cfg.future_wind_steps==cfg.output_horizon==1
    assert cfg.multi_step_output and cfg.snapshots==24
    report={'defaults':{'model':cfg.model_name,'horizon_h':1,'history_h':24,'multi_step':True}}
    for p in ROOT.glob('*.py'):
        text=p.read_text(encoding='utf-8-sig')
        assert not CHINESE.search(text),'Non-English text found in '+p.name
        tree=ast.parse(text)
        for t in tokenize.generate_tokens(io.StringIO(text).readline):
            assert not (t.type==tokenize.COMMENT and CHINESE.search(t.string)),(p.name,t.start)
        for n in ast.walk(tree):
            if isinstance(n,ast.Expr) and isinstance(n.value,ast.Constant) and isinstance(n.value.value,str):
                assert not CHINESE.search(n.value.value),(p.name,n.lineno)
    report['syntax_and_english_comments']=True
    sets=[set(getattr(cfg,k)) for k in ('train_files','val_files','test_files')]
    assert [len(v) for v in sets]==[73,16,16]
    assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
    assert set.union(*sets)==set(cfg.all_files) and len(cfg.all_files)==105
    report['split_events']=[73,16,16]
    with nc.Dataset(str(Path(cfg.data_dir)/cfg.mesh_ref_file)) as ds:
        ds.set_auto_mask(False)
        coords={k:np.array(ds[k][:]) for k in ('lon','lat','nv')}
    files=[]
    for name in cfg.all_files:
        path=Path(cfg.data_dir)/name
        with nc.Dataset(str(path)) as ds:
            ds.set_auto_mask(False)
            for k in ('lon','lat','nv'): assert np.array_equal(ds[k][:],coords[k]),(name,k)
            for k in ('zeta','uwind_speed','vwind_speed','h','time'): assert k in ds.variables,(name,k)
            times=np.asarray(ds['time'][:],float)
            exact=np.asarray(ds['Itime'][:],float)+np.asarray(ds['Itime2'][:],float)/86400000
            assert np.all(np.diff(exact)>0),name
            nnode=len(ds.dimensions['node'])
        pressure=dataset._get_air_press_path(cfg,name)
        with nc.Dataset(pressure) as ds:
            ds.set_auto_mask(False)
            pt=np.asarray(ds['time'][:],float)
            var=ds[cfg.air_press_var_name]
            assert len(ds.dimensions['node'])==nnode
            _,diff=dataset._match_time_indices_nearest(pt,times,cfg.air_press_time_tol_days)
        files.append({'file':name,'records':len(times),'pressure':str(Path(pressure).relative_to(ROOT)), 'max_time_offset_days':float(diff.max())})
    report['input_headers_and_pressure_alignment']=files
    report['cpu_forward_backward']=[]
    edges=torch.tensor([[0,1,1,2,2,3,3,4,4,0],[1,0,2,1,3,2,4,3,0,4]],dtype=torch.long)
    for encoder in ('temporal_conv_gcn','gru_gcn','lstm_gcn'):
        for horizon in (1,3,12):
            c=copy.deepcopy(cfg);c.model_name=encoder
            c.forward_time=c.future_wind_steps=c.output_horizon=horizon
            model=GNN(c)
            x=torch.randn(5,get_total_input_dim(c))
            y=model(x,edges)
            assert tuple(y.shape)==(5,horizon)
            loss=y.square().mean();loss.backward()
            assert torch.isfinite(y).all()
            assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            report['cpu_forward_backward'].append({'encoder':encoder,'horizon_h':horizon,'shape':list(y.shape),'passed':True})
    for entry in ('train.py','predict.py'):
        cmd=[sys.executable,str(ROOT/entry),'--help']
        run=subprocess.run(cmd,capture_output=True,text=True,encoding='utf-8',errors='replace')
        assert run.returncode==0,run.stderr
        assert '{1,3,12}' in run.stdout,run.stdout
        run=subprocess.run([sys.executable,str(ROOT/entry),'--horizon','6'],capture_output=True,text=True,encoding='utf-8',errors='replace')
        assert run.returncode==2,(entry,run.returncode,run.stderr)
    report['cli_rejects_6h']=True
    import model as network
    bad_cfg=copy.deepcopy(cfg);bad_cfg.multi_step_loss_weights=[-1,1,1]
    invalid_calls=[lambda:Config(model_name='invalid'),
                   lambda:dataset._extract_numeric_prefix_from_fname('invalid.nc'),
                   lambda:network._canonical_model_name('invalid'),
                   lambda:training._get_step_weights(bad_cfg,torch.device('cpu'),torch.float32,3)]
    for call in invalid_calls:
        try:call()
        except (ValueError,KeyError,RuntimeError) as exc:
            assert str(exc) and not CHINESE.search(str(exc))
        else:raise AssertionError('Expected an English diagnostic error.')
    report['english_error_paths']=True
    # Check that every node contributes to the training loss and metrics.
    y=torch.zeros(5,3)
    pred=torch.ones(5,3,requires_grad=True)
    loss=training._full_grid_loss(pred,y,cfg,torch.ones(5))
    assert torch.allclose(loss,torch.tensor(1.0))
    loss.backward()
    assert torch.all(pred.grad!=0)
    acc=FullGridMetrics()
    a=np.arange(15,dtype=float).reshape(5,3)
    acc.update(a+2,a)
    assert acc.result()['all_steps']['count']==15
    assert acc.result()['final_lead']['count']==5
    assert acc.result()['all_steps']['RMSE_m']==2.0
    table=node_metrics(np.vstack([a[:,0]+2,a[:,0]+3]),np.vstack([a[:,0],a[:,0]+1]))
    assert len(table)==5 and np.allclose(table.RMSE_m,2)
    report['full_grid_loss_and_metrics']=True
    # Exercise the real event loader.
    c=copy.deepcopy(cfg);c.data_fname='2402_wind_0001.nc'
    raw=dataset.load_fvcom_data(c)
    assert raw['zeta'].shape==(65,20694)
    # This temporary scaler tests the pipeline only; it is never saved or used for training.
    scaled,_=dataset.normalise_data(raw,save_path=None)
    samples=dataset.MultiTyphoonDataset([scaled],c,mode='train')
    sample=samples[18]
    assert sample.x.shape==(20694,51) and sample.y.shape==(20694,1)
    report['event_loader_smoke_test']={'event':'2402','samples':len(samples),'x_shape':list(sample.x.shape),'y_shape':list(sample.y.shape),'temporary_scaler_saved':False}
    report['status']='passed'
    print(json.dumps({k:v for k,v in report.items() if k!='input_headers_and_pressure_alignment'},indent=2))

if __name__=='__main__': main()
