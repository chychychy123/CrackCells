"""Matched U-Net. Methods I (input) and S (4x4 support factorization)."""
import torch
from torch import nn
import torch.nn.functional as F

def evidence(x,use_i):
    # input N1HW, in [0,1]; simultaneously compute first two moments
    raw=(x-.5)*4
    if not use_i:
        return raw.expand(-1,3,-1,-1)
    z=torch.cat((x,x.square()),1)
    def avg(n):
        # separable box filter, reflected boundary
        k=n//2
        v=F.avg_pool2d(F.pad(z,(k,k,0,0),'reflect'),(1,n),1)
        return F.avg_pool2d(F.pad(v,(0,0,k,k),'reflect'),(n,1),1)
    def ring(n,k):
        m,q=(avg(n) if use_i==2 else (n*n*avg(n)-k*k*avg(k))/(n*n-k*k)).chunk(2,1)
        return ((x-m)/((q-m.square()).clamp_min(0)+.02**2).sqrt()).clamp(-4,4)
    return torch.cat([raw,ring(15,3),ring(31,7)],1)

def double(cin,cout):
    blocks=[]
    for ch in (cin,cout):
        blocks.extend([nn.Conv2d(ch,cout,3,padding=1,bias=False), nn.BatchNorm2d(cout),nn.ReLU(True)])
    return nn.Sequential(*blocks)

class Basic(nn.Module):
    def __init__(self,cin,cout,stride):
        super().__init__()
        self.body=nn.Sequential(nn.Conv2d(cin,cout,3,stride,1,bias=False),nn.BatchNorm2d(cout),nn.ReLU(inplace=True),
                                nn.Conv2d(cout,cout,3,1,1,bias=False),nn.BatchNorm2d(cout))
        self.skip=nn.Identity() if stride==1 and cin==cout else nn.Sequential(nn.Conv2d(cin,cout,1,stride,bias=False),nn.BatchNorm2d(cout))
    def forward(self,x):
        return F.relu(self.body(x)+self.skip(x),inplace=True)

class Net(nn.Module):
    def __init__(self,support=0,width=64):
        super().__init__()
        assert width==64
        self.stem=nn.Sequential(nn.Conv2d(3,64,7,2,3,bias=False),nn.BatchNorm2d(64),nn.ReLU(inplace=True))
        self.stages=nn.ModuleList([nn.Sequential(Basic(c,t,k),Basic(t,t,1)) for c,t,k in
                                  [(64,64,1),(64,128,2),(128,256,2),(256,512,2)]])
        for m in self.modules():
            if isinstance(m,nn.Conv2d): nn.init.kaiming_normal_(m.weight,mode='fan_out',nonlinearity='relu')
        widths=[512,256,128,64,32,16]
        self.up=nn.ModuleList([nn.ConvTranspose2d(i,j,2,2) for i,j in zip(widths,widths[1:])])
        self.dec=nn.ModuleList([double(i+j,j) for i,j in zip([256,128,64,64,0],widths[1:])])
        self.out=nn.Conv2d(16,1,1)
        self.auxonly=support==2
        self.mode=support
        self.support=nn.Conv2d(64,1,1) if support and support!=5 else None
    def forward(self,x):
        x=self.stem(x)
        xs=[x]
        x=F.max_pool2d(x,3,2,1)
        for b in self.stages:
            x=b(x);xs.append(x)
        s=None
        for j,(u,d) in enumerate(zip(self.up,self.dec)):
            x=u(x)
            x=d(torch.cat([xs[3-j],x],1) if j<4 else x)
            if j==2 and self.support is not None:s=self.support(x).float()
        h=self.out(x).float()
        if s is None:return h,None,(None if self.mode==5 else h)
        if self.auxonly:return h,s,None
        if self.mode==4:return h,s,h
        a=F.interpolate(s,scale_factor=4,mode='nearest')
        # logit(sigmoid(h)*sigmoid(a)), implemented without log(0)
        return h+a-torch.logaddexp(F.softplus(h),a),s,(None if self.mode==3 else h)

def dice(logit,gt):
    p=logit.sigmoid()
    return (1-(2*(p*gt).sum((2,3))+1)/((p+gt).sum((2,3))+1)).mean()

def criterion(out,y):
    z,s,h=out
    loss=F.binary_cross_entropy_with_logits(z,y)+dice(z,y)
    if s is None and h is not None:return loss
    t=F.max_pool2d(y,4)
    if s is None:
        mask=F.interpolate(t,scale_factor=4,mode='nearest')
        cond=F.binary_cross_entropy_with_logits(z,y,reduction='none')
        return loss+.5*((cond*mask).sum((2,3))/mask.sum((2,3)).clamp_min(1)).mean()
    if h is None:return loss+.5*(F.binary_cross_entropy_with_logits(s,t)+dice(s,t))
    mask=F.interpolate(t,scale_factor=4,mode='nearest')
    cond=F.binary_cross_entropy_with_logits(h,y,reduction='none')
    cond=((cond*mask).sum((2,3))/mask.sum((2,3)).clamp_min(1)).mean()
    return loss+.5*(F.binary_cross_entropy_with_logits(s,t)+dice(s,t)+cond)
