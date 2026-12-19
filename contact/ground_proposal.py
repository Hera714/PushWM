"""Train a candidate generator on observed DINO-WM training branches only.

The inverse model receives a pair of frozen visual embeddings and current
and goal pusher readings. It never updates the world model. At test time
replace only half of the first generation; DINO-WM still owns the cost.
"""
from pathlib import Path
import hashlib
import json


VERSION = "dino-inverse-proposal-1"
ACTION_SCALE = .12
CHANNELS = 8
WIDTH = 7*7*CHANNELS


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(2**21), b""):
            h.update(block)
    return h.hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def write(path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def feature(z, center, scale):
    """Keep the leading PCA channels, pooled over spatial 2x2 patch cells."""
    require(tuple(z.shape[-2:])==(196,384) and tuple(scale.shape)==(384,CHANNELS),
            "unrecognized DINO patch geometry")
    x = (z.float()-center) @ scale
    return x.reshape(*x.shape[:-2],7,2,7,2,CHANNELS).mean((-4,-2)).flatten(-3)


def mask_goal(prop, mode):
    """Mask before computing the differences, for fit and online deployment."""
    require(mode in ("full","goal_xy") and tuple(prop.shape[1:])==(2,4), "bad goal masking")
    if mode == "full":
        return prop
    clean = prop.clone()
    clean[:,1,2:] = 0.
    return clean


def pair_input(latent, prop):
    import torch
    require(tuple(latent.shape[1:])==(2,WIDTH) and tuple(prop.shape)==(len(latent),2,4),
            "only current/target DINO and pusher inputs")
    start, target = latent.unbind(1)
    p0, p1 = prop.float().unbind(1)
    return torch.cat((start,target-start),1), torch.cat((p0,p1,p1-p0),1)


def architecture():
    import torch
    from torch import nn

    class Proposal(nn.Module):
        def __init__(self):
            super().__init__()
            self.vision=nn.Sequential(nn.Linear(2*WIDTH,96),nn.LayerNorm(96),
                                      nn.SiLU(),nn.Dropout(.08))
            self.body=nn.Sequential(nn.Linear(12,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU())
            self.joint=nn.Sequential(nn.Linear(160,128),nn.SiLU(),nn.Linear(128,96),nn.SiLU())
            self.policy=nn.Linear(96,6)

        def hidden(self,x,p):
            return self.joint(torch.cat((self.vision(x), self.body(p)),1))

        def forward(self,x,p):
            return self.policy(self.hidden(x,p)).reshape(-1,3,2)
    return Proposal()


def train_one(data, method, args):
    import torch
    torch.manual_seed(args.seed)
    model=architecture()
    # Match RNG consumption before dropout in the original training schedule.
    torch.nn.Linear(96,9)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.01)
    order_rng=torch.Generator().manual_seed(args.seed+123)
    require(method in ("P","V"), "Expected proprioceptive or visual proposal")
    x,p,a=data[:3]
    if method=="P":
        x=torch.zeros_like(x)
    y=a/ACTION_SCALE
    history=[]
    stamp=hashlib.sha256()
    for epoch in range(args.epochs):
        perm=torch.randperm(len(x),generator=order_rng)
        stamp.update(perm.numpy().tobytes())
        agg=torch.zeros(4)
        for ids in perm.split(args.batch):
            optimizer.zero_grad(set_to_none=True)
            hidden=model.hidden(x[ids],p[ids])
            pred=model.policy(hidden).reshape(-1,3,2)
            diff=pred-y[ids]
            action=diff.square().mean()
            total=diff.sum(1).square().mean()
            loss=action+.5*total
            event_loss=loc_loss=action.new_zeros(())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            agg+=torch.stack([action,total,event_loss,loc_loss]).detach()*len(ids)
        require(torch.isfinite(agg).all(), "nonfinite fit")
        history.append((agg/len(x)).tolist())
        if epoch==0 or epoch+1 in (args.epochs,args.epochs//2):
            print(method,epoch+1,history[-1],flush=True)
    model.eval()
    with torch.no_grad():
        pred=torch.cat([model(b,d) for b,d in zip(x.split(512),p.split(512))])*ACTION_SCALE
    residual=(a-pred).reshape(len(x),6).double()
    record=dict(training_order=stamp.hexdigest(), history=history,
                mse=float(residual.square().mean()),aux_discarded=True)
    return model.state_dict(),residual,record
