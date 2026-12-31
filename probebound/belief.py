"""Discrete Bayesian system identification over mass and kinetic friction."""
import numpy as np
from .physics import predict, SIGMA_X, SIGMA_V

class Belief:
    def __init__(self, masses=None, frictions=None):
        self.masses=np.linspace(.65,1.65,25) if masses is None else np.asarray(masses)
        self.frictions=np.linspace(.10,.40,31) if frictions is None else np.asarray(frictions)
        self.mass,self.mu=np.meshgrid(self.masses,self.frictions,indexing="ij")
        if np.any(self.mass<=0) or np.any(self.mu<=0): raise ValueError("invalid parameter grid")
        self.w=np.full(self.mass.shape,1/self.mass.size)
    @property
    def entropy(self):
        p=self.w[self.w>0]
        return float(-np.sum(p*np.log2(p)))
    def update(self,action,obs):
        x,v=predict(action,self.mass,self.mu)
        ll=-.5*((obs.displacement-x)/SIGMA_X)**2-.5*((obs.peak_speed-v)/SIGMA_V)**2
        # Reject observations incompatible with every modeled parameter pair.
        if np.max(ll) < -.5 * 5.5**2:
            return False
        score=np.log(np.maximum(self.w,1e-300))+ll
        score-=score.max()
        self.w=np.exp(score); self.w/=self.w.sum()
        return True
    def mean(self):
        return float(np.sum(self.w*self.mass)),float(np.sum(self.w*self.mu))
    def interval(self, values, level=.90):
        idx=np.argsort(values.ravel()); c=np.cumsum(self.w.ravel()[idx])
        return [float(values.ravel()[idx[min(np.searchsorted(c,p),len(idx)-1)]]) for p in ((1-level)/2, (1+level)/2)]
    def summary(self):
        m,mu=self.mean()
        return {"mass_mean_kg":m,"mu_mean":mu,"mass_90pct":self.interval(self.mass),
                "mu_90pct":self.interval(self.mu),"entropy_bits":self.entropy}
    def predictive(self,action):
        return predict(action,self.mass,self.mu)
    def information_proxy(self,x,v):
        """Entropy of noisily resolvable predictions; not exact mutual information."""
        bx=np.rint(x/(2*SIGMA_X)).astype(int).ravel()
        bv=np.rint(v/(2*SIGMA_V)).astype(int).ravel()
        # Joint bin labels preserve ambiguity between mass/friction combinations.
        labels=bx*(bv.max()+1)+bv
        _,ind=np.unique(labels,return_inverse=True)
        p=np.bincount(ind,weights=self.w.ravel());p=p[p>0]
        return float(-np.sum(p*np.log2(p)))
