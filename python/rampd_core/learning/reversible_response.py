"""Statistical response candidates, not hard support or permission gates."""
import torch
from torch import nn
from .response_hazard import hazard_log_mass

class ReversibleResponse(nn.Module):
    """Separate history baseline and learned dynamic correction. One sequence
    is one proposed path; features at j describe start of interval j+1.
    No bidirectional attention; temporal state is causal. No hard legal gate.
    """
    def __init__(self, static_dim, dynamic_dim, width=24):
        super().__init__(); self.base=nn.Sequential(nn.Linear(static_dim,width),nn.SiLU(),nn.Linear(width,1));self.context=nn.Linear(static_dim,width);self.rnn=nn.GRU(dynamic_dim,width,batch_first=True);self.residual=nn.Linear(width,1)
        nn.init.zeros_(self.residual.weight);nn.init.zeros_(self.residual.bias)
    def forward(self,static,dynamic):
        if static.ndim!=2 or dynamic.ndim!=3 or len(static)!=len(dynamic) or dynamic.shape[1]<1:raise ValueError('feature shape')
        z,_=self.rnn(dynamic,torch.tanh(self.context(static)).unsqueeze(0));return self.base(static)+self.residual(z).squeeze(-1)

class ConditionAgeResponse(nn.Module):
    """Declared mechanism comparator: empirical log-odds by condition age
    with shrinkage plus a small learned residual. Only the DECLARED caller
    may impose its known eligibility gate, never actual traffic legality."""
    def __init__(self, probabilities,dim):
        super().__init__();p=torch.as_tensor(probabilities,dtype=torch.float32)
        if p.ndim!=1 or len(p)<1 or not torch.isfinite(p).all() or (p<=0).any() or (p>=1).any():raise ValueError('probabilities')
        self.register_buffer('logodds',torch.logit(p));self.res=nn.Sequential(nn.Linear(dim,16),nn.SiLU(),nn.Linear(16,1));nn.init.zeros_(self.res[-1].weight);nn.init.zeros_(self.res[-1].bias)
    def forward(self,x,bins):
        if bins.dtype!=torch.long or (bins<0).any() or (bins>=len(self.logodds)).any():raise ValueError('age bin')
        return self.logodds[bins]+self.res(x).squeeze(-1)

def mix_path_mass(logits,weights,unknown_mass):
    """Mix complete response distributions after pathwise survival, never
    average hazards before the survival product. Caller establishes paths.
    Unknown mass stays explicit (statistical, not a safety certificate)."""
    if logits.ndim!=3 or weights.shape!=logits.shape[:2] or unknown_mass.shape!=logits.shape[:1]:raise ValueError('shape')
    if not torch.isfinite(weights).all() or not torch.isfinite(unknown_mass).all() or (weights<0).any() or (unknown_mass<0).any() or not torch.allclose(weights.sum(-1)+unknown_mass,torch.ones_like(unknown_mass),rtol=0,atol=1e-6):raise ValueError('mass')
    mass=(hazard_log_mass(logits).exp()*weights.unsqueeze(-1)).sum(1)
    lo=mass[:,1:].sum(-1);return mass,lo,(lo+unknown_mass).clamp(max=1)

class ProtectedHistoryResponse(nn.Module):
    """Candidate: frozen time-dependent diagnostic history baseline plus a
    causal dynamic *contrast*. No future evidence => exactly baseline logits.
    Does not replace the original full trajectory/start predictor.
    """
    def __init__(self, history, static_dim, dynamic_dim, width=24):
        super().__init__()
        import copy
        self.history=copy.deepcopy(history).requires_grad_(False)
        self.context=nn.Linear(static_dim,width)
        self.rnn=nn.GRU(dynamic_dim,width,batch_first=True)
        self.residual=nn.Linear(width,1,bias=False)
        nn.init.zeros_(self.residual.weight)
    def forward(self,static,dynamic):
        if static.ndim!=2 or dynamic.ndim!=3 or len(static)!=len(dynamic) or dynamic.shape[1]<1:raise ValueError('feature shape')
        n,h,_=dynamic.shape
        tick=torch.arange(h,device=static.device,dtype=static.dtype)[None,:,None]/h
        hist=self.history(torch.cat((static[:,None,:].expand(-1,h,-1),tick.expand(n,-1,-1)),dim=-1))
        hidden=torch.tanh(self.context(static)).unsqueeze(0)
        z,_=self.rnn(dynamic,hidden);z0,_=self.rnn(torch.zeros_like(dynamic),hidden)
        return hist+self.residual(z-z0).squeeze(-1)
