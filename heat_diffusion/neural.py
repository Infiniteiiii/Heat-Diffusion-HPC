"""Time-conditioned PyTorch U-Net for temperature rise in kelvin."""
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .fields import CHECKPOINT, MATERIALS, N


def encode(rows, rates):
    # Use 8 W as a reference. With fixed properties, rise scales with input power.
    alpha = np.array([m.diffusivity for m in MATERIALS.values()])[rows[:,0].astype(int)]
    power = rows[:,4,None,None]
    reference = rates*8/np.maximum(power,1e-8)
    channels = np.stack(np.broadcast_arrays(reference/4, alpha[:,None,None]*1e4,
                                             rows[:,5,None,None]/15),axis=1)
    return torch.tensor(channels,dtype=torch.float32), torch.tensor(
        power[:,None]/8,dtype=torch.float32)


def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.SiLU(),
                         nn.Conv2d(b,b,3,padding=1),nn.SiLU())


class UNet(nn.Module):
    def __init__(self,width=16):
        super().__init__()
        self.first = block(3,width)
        self.second = block(width,width*2)
        self.center = block(width*2,width*4)
        self.up2 = block(width*6,width*2)
        self.up1 = block(width*3,width)
        self.head = nn.Conv2d(width,1,1)

    def forward(self,x):
        a = self.first(x)
        b = self.second(F.avg_pool2d(a,2))
        c = self.center(F.avg_pool2d(b,2))
        d = self.up2(torch.cat([b,F.interpolate(c,size=b.shape[-2:])],1))
        e = self.up1(torch.cat([a,F.interpolate(d,size=a.shape[-2:])],1))
        # Exact Dirichlet edges and zero initial rise.
        return F.pad(self.head(e)[:,:,1:-1,1:-1],(1,1,1,1))*x[:,2:3]*15


def physics_loss(model,x,rise):
    """Residual of one explicit step, evaluated at the solver's own time step."""
    alpha = x[:,1:2,:1,:1]*1e-4
    time = x[:,2:3,:1,:1]*15
    rx = alpha/((.1/(N-1))**2)
    ry = alpha/((.08/(N-1))**2)
    dt = time/torch.ceil(time*(rx+ry)/.45).clamp_min(1)
    earlier = x.clone()
    earlier[:,2:3] = (time-dt)/15
    prev = model(earlier)
    center = prev[:,:,1:-1,1:-1]
    heating = x[:,:1,1:-1,1:-1]*4
    rhs = (rx*(prev[:,:,1:-1,2:]+prev[:,:,1:-1,:-2]-2*center)
           +ry*(prev[:,:,2:,1:-1]+prev[:,:,:-2,1:-1]-2*center)+heating)
    return F.mse_loss((rise[:,:,1:-1,1:-1]-center)/dt,rhs)


@lru_cache(maxsize=6)
def load_model(path, modified):
    checkpoint = torch.load(path,map_location="cpu",weights_only=True)
    model = UNet(checkpoint["width"])
    model.load_state_dict(checkpoint["state"])
    return model.eval()


@torch.inference_mode()
def predict(rows,rates,path=CHECKPOINT):
    x,scale = encode(rows,rates)
    return (load_model(path,path.stat().st_mtime_ns)(x)*scale)[:,0].numpy()
