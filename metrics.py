"""Compute streaming physical-unit metrics across all mesh nodes."""
import numpy as np
import torch


def inverse_water_level(values, scaler):
    """Apply the fitted node-wise inverse transform to [nodes, steps]."""
    values=np.asarray(values,dtype=np.float64)
    if scaler is None:
        return values
    return (values-np.asarray(scaler.min_)[:,None])/np.asarray(scaler.scale_)[:,None]


class FullGridMetrics:
    def __init__(self):
        self.n=None
        self.sse=None
        self.sae=None
        self.total=None
        self.total2=None

    def update(self, pred, true):
        pred=np.asarray(pred,dtype=np.float64)
        true=np.asarray(true,dtype=np.float64)
        if pred.shape!=true.shape or pred.ndim!=2:
            raise ValueError("Expected matching [nodes, steps] arrays.")
        if not np.isfinite(pred).all() or not np.isfinite(true).all():
            raise ValueError("Non-finite prediction or target.")
        if self.n is None:
            self.n=np.zeros(pred.shape[1],dtype=np.int64)
            self.sse=np.zeros(pred.shape[1]);self.sae=np.zeros(pred.shape[1])
            self.total=np.zeros(pred.shape[1]);self.total2=np.zeros(pred.shape[1])
        error=pred-true
        self.n+=true.shape[0]
        self.sse+=(error**2).sum(axis=0);self.sae+=abs(error).sum(axis=0)
        self.total+=true.sum(axis=0);self.total2+=(true**2).sum(axis=0)

    def result(self):
        if self.n is None or (self.n==0).any():
            raise ValueError("No valid full-grid samples.")
        def metric(n,se,ae,sy,sy2):
            sst=max(0.,float(sy2-sy*sy/n))
            return {'count':int(n),'RMSE_m':float(np.sqrt(se/n)),
                    'MAE_m':float(ae/n),'R2':float(1-se/sst) if sst>0 else None}
        steps=[metric(*v) for v in zip(self.n,self.sse,self.sae,self.total,self.total2)]
        return {'support':'all mesh nodes; pooled node-target samples',
                'all_steps':metric(self.n.sum(),self.sse.sum(),self.sae.sum(),self.total.sum(),self.total2.sum()),
                'per_step':steps,'final_lead':steps[-1]}


def evaluate_physical_loader(model,loader,device,scaler):
    model.eval();acc=FullGridMetrics()
    with torch.no_grad():
        for data in loader:
            data=data.to(device)
            pred=model(data.x,data.edge_index).detach().cpu().numpy()
            true=data.y.detach().cpu().numpy()
            acc.update(inverse_water_level(pred,scaler),inverse_water_level(true,scaler))
    return acc.result()
