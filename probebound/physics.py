"""One-dimensional Coulomb contact model in SI units.

A pusher applies a constant positive force for duration seconds, then releases.
The slider coasts to rest under kinetic friction. Static friction is higher
than kinetic friction; the ratio is an explicit modeling assumption.
"""
from dataclasses import dataclass
import numpy as np

G=9.81
STATIC_RATIO=1.18
SIGMA_X=.0025
SIGMA_V=.018
SIGMA_POS=.0015

@dataclass(frozen=True)
class Action:
    force: float
    duration: float

@dataclass(frozen=True)
class Limits:
    max_force: float=8.
    max_duration: float=.8
    max_speed: float=.8
    workspace: float=.40
    goal: float=.25
    tolerance: float=.025
    risk: float=.02

@dataclass(frozen=True)
class Observation:
    displacement: float
    peak_speed: float
    position: float

def predict(action, mass, mu):
    """Distance after pulse AND coast, and peak pulse speed; vectorized."""
    mass,mu=np.asarray(mass),np.asarray(mu)
    if np.any(mass<=0) or np.any(mu<=0):
        raise ValueError("mass and friction must be positive")
    a=np.where(action.force>STATIC_RATIO*mu*mass*G, np.maximum(action.force/mass-mu*G,0),0.)
    velocity=a*action.duration
    distance=.5*a*action.duration**2 + velocity**2/(2*mu*G)
    return distance,velocity

class World:
    """Simulator; true parameters are not passed to the policy."""
    def __init__(self,mass,mu,seed=0,limits=Limits()):
        if mass<=0 or mu<=0: raise ValueError("physical parameters must be positive")
        self.mass=float(mass);self.mu=float(mu);self.position=0.
        self.limits=limits;self.rng=np.random.default_rng(seed)
        self.trace=[]
    def execute(self,action):
        if not (0<=action.force<=self.limits.max_force and 0<action.duration<=self.limits.max_duration):
            raise ValueError("command outside actuator envelope")
        x,v=predict(action,self.mass,self.mu)
        x,v=float(x),float(v)
        self.position+=x
        self.trace.append({"force":action.force,"duration":action.duration,"distance":x,"peak_speed":v,
                           "position":self.position,"violation":v>self.limits.max_speed or self.position>self.limits.workspace})
        return Observation(x+self.rng.normal(0,SIGMA_X),v+self.rng.normal(0,SIGMA_V),
                           self.position+self.rng.normal(0,SIGMA_POS))
