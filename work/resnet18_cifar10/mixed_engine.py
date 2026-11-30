"""Device-aware cached-prefix engine: CPU float64 or CUDA float32, TF32 off.

Scalar interventions replace the exact convolution preactivation using its
linear dependence on one kernel entry. This is an actual perturbed forward,
not a Taylor approximation. Direct weight edits validate the implementation.
"""
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn.functional as F
from .model import blocks
from .common import normalize,set_parameters

@dataclass
class Prefix:
    name:str
    block_index:int
    which:str
    x:torch.Tensor
    z:torch.Tensor
    identity:torch.Tensor

class InterventionEngine:
    def __init__(self,model,raw,labels,batch=8):
        self.device=next(model.parameters()).device; self.dtype=next(model.parameters()).dtype
        assert (self.device.type,self.dtype) in [('cpu',torch.float64),('cuda',torch.float32)]
        self.tolerance=1e-10 if self.dtype==torch.float64 else 2e-5
        self.model=model.eval();set_parameters(model,False)
        self.x=normalize(raw.to(self.device),self.dtype);self.y=labels.to(self.device);self.batch=batch;self.blocks=blocks(model)

    @torch.inference_mode()
    def logits(self):
        return torch.cat([self.model(x) for x in self.x.split(self.batch)])

    @torch.inference_mode()
    def losses(self):
        return F.cross_entropy(self.logits(),self.y,reduction='none').detach().cpu().numpy()

    def after(self,z,identity,index,which):
        block=self.blocks[index][1]
        h=block.conv2(block.relu(z)) if which=='conv1' else z
        h=block.relu(h+identity)
        for _,later in self.blocks[index+1:]:h=later(h)
        h=self.model.avgpool(h).flatten(1)
        return self.model.fc(h)

    @torch.no_grad()
    def prefix(self,name):
        block_name,which=name.rsplit('.',1);index=[n for n,_ in self.blocks].index(block_name)
        assert which in ['conv1','conv2']
        xs=[];zs=[];identities=[]
        for x in self.x.split(self.batch):
            h=self.model.maxpool(self.model.relu(self.model.bn1(self.model.conv1(x))))
            for _,prior in self.blocks[:index]:h=prior(h)
            block=self.blocks[index][1];identity=h if block.downsample is None else block.downsample(h)
            inp=h if which=='conv1' else block.relu(block.conv1(h))
            z=getattr(block,which)(inp)
            xs.append(inp.detach());zs.append(z.detach());identities.append(identity.detach())
        xx=torch.cat(xs);zz=torch.cat(zs)
        identity=xx if which=='conv1' and self.blocks[index][1].downsample is None else torch.cat(identities)
        return Prefix(name,index,which,xx,zz,identity)

    def basis(self,prefix,indices):
        conv=self.model.get_submodule(prefix.name);shape=conv.weight.shape
        coords=[np.unravel_index(int(i),shape) for i in indices];basis=[]
        sy,sx=conv.stride;py,px=conv.padding;dy,dx=conv.dilation;hh,ww=prefix.z.shape[-2:]
        assert conv.groups==1
        for _,inc,ky,kx in coords:
            x=F.pad(prefix.x[:,int(inc):int(inc)+1],(px,px,py,py))
            basis.append(x[:,:,int(ky)*dy:int(ky)*dy+hh*sy:sy,int(kx)*dx:int(kx)*dx+ww*sx:sx])
        return torch.cat(basis,1),torch.tensor([int(c[0]) for c in coords],dtype=torch.long,device=self.device)

    @torch.no_grad()
    def baseline_from_prefix(self,prefix):
        result=[]
        for i in range(0,len(self.y),self.batch):
            z=self.after(prefix.z[i:i+self.batch],prefix.identity[i:i+self.batch],prefix.block_index,prefix.which)
            result.append(F.cross_entropy(z,self.y[i:i+self.batch],reduction='none'))
        return torch.cat(result).detach().cpu().numpy()

    @torch.no_grad()
    def scalar(self,prefix,index,delta,limit=None):
        basis,outs=self.basis(prefix,[index]);result=[];n=len(self.y) if limit is None else limit
        for i in range(0,n,self.batch):
            end=min(n,i+self.batch)
            z=prefix.z[i:end].clone();z[:,outs[0]]+=float(delta)*basis[i:end,0]
            logits=self.after(z,prefix.identity[i:end],prefix.block_index,prefix.which)
            result.append(F.cross_entropy(logits,self.y[i:end],reduction='none'))
        return torch.cat(result).detach().cpu().numpy()

    def derivatives(self,prefix,indices):
        """Exact CE gradient and Hessian diagonal for only the fixed coordinates."""
        basis,outs=self.basis(prefix,indices);gg=torch.zeros(len(indices),dtype=self.dtype,device=self.device);hh=gg.clone()
        for i in range(0,len(self.y),self.batch):
            theta=torch.zeros(len(indices),dtype=self.dtype,device=self.device,requires_grad=True)
            z=prefix.z[i:i+self.batch].index_add(1,outs,basis[i:i+self.batch]*theta[None,:,None,None])
            logits=self.after(z,prefix.identity[i:i+self.batch],prefix.block_index,prefix.which)
            loss=F.cross_entropy(logits,self.y[i:i+self.batch],reduction='sum')
            grad=torch.autograd.grad(loss,theta,create_graph=True)[0];gg+=grad.detach()
            for j in range(len(indices)):
                diag=torch.autograd.grad(grad[j],theta,retain_graph=j<len(indices)-1)[0][j]
                hh[j]+=diag.detach()
            del theta,z,logits,loss,grad
        return gg.detach().cpu().numpy()/len(self.y),hh.detach().cpu().numpy()/len(self.y)

    @torch.no_grad()
    def validate_scalar(self,prefix,index,delta):
        w=self.model.get_submodule(prefix.name).weight;old=w.flatten()[index].item();n=min(4,len(self.y))
        try:
            w.flatten()[index]=old+delta
            direct=F.cross_entropy(self.model(self.x[:n]),self.y[:n],reduction='none').detach().cpu().numpy()
        finally:w.flatten()[index]=old
        via_cache=self.scalar(prefix,index,delta,limit=n);err=float(np.max(abs(direct-via_cache)))
        assert err<self.tolerance,('cached intervention differs from direct edit',prefix.name,err)
        return err

    @torch.no_grad()
    def coupled(self,prefix,channel,new_row,new_column,limit=None):
        assert prefix.which=='conv1'
        block=self.blocks[prefix.block_index][1];old_column=block.conv2.weight[:,channel].clone()
        row_delta=new_row-block.conv1.weight[channel]
        result=[];n=len(self.y) if limit is None else limit
        try:
            block.conv2.weight[:,channel].copy_(new_column)
            for i in range(0,n,self.batch):
                end=min(n,i+self.batch)
                correction=F.conv2d(prefix.x[i:end],row_delta[None],None,block.conv1.stride,block.conv1.padding,block.conv1.dilation)
                z=prefix.z[i:end].clone();z[:,channel]+=correction[:,0]
                logits=self.after(z,prefix.identity[i:end],prefix.block_index,'conv1')
                result.append(F.cross_entropy(logits,self.y[i:end],reduction='none'))
        finally:block.conv2.weight[:,channel].copy_(old_column)
        return torch.cat(result).detach().cpu().numpy()

    @torch.no_grad()
    def validate_coupled(self,prefix,channel,new_row,new_column):
        block=self.blocks[prefix.block_index][1];w1=block.conv1.weight[channel].clone();w2=block.conv2.weight[:,channel].clone();n=min(4,len(self.y))
        try:
            block.conv1.weight[channel].copy_(new_row);block.conv2.weight[:,channel].copy_(new_column)
            direct=F.cross_entropy(self.model(self.x[:n]),self.y[:n],reduction='none').detach().cpu().numpy()
        finally:block.conv1.weight[channel].copy_(w1);block.conv2.weight[:,channel].copy_(w2)
        cached=self.coupled(prefix,channel,new_row,new_column,limit=n);err=float(np.max(abs(direct-cached)))
        assert err<self.tolerance,('coupled support or cached identity incorrect',prefix.name,err)
        return err
