"""Policy sees only noisy observations and its model, never ground truth."""
from dataclasses import dataclass
import numpy as np
from .physics import Action, Limits, predict
from .belief import Belief

@dataclass
class Decision:
    action: Action | None
    kind: str
    reason: str
    predicted_risk: float=0.
    predicted_distance: float=0.
    score: float=0.
    candidate_count: int=0
    rejected_count: int=0

class Policy:
    def __init__(self,limits=Limits(),mode="active"):
        if mode not in ("active","robust","nominal"): raise ValueError("unknown policy")
        self.limits=limits;self.mode=mode;self.belief=Belief()
    def candidates(self,probe=False):
        durations=(.04,.06,.08,.10,.12,.14,.16) if probe else np.arange(.04,.801,.02)
        return [Action(float(f),float(round(t,3))) for f in np.arange(1,self.limits.max_force+.001,.5)
                for t in durations if t<=self.limits.max_duration]
    def risks(self,x,v,position,probe=False):
        # Position margin accounts approximately for sensor noise.
        end_cap=min(self.limits.workspace, self.limits.goal+.01) if probe else self.limits.workspace
        bad=(position+x+.005>end_cap)|(v>self.limits.max_speed)
        return float(np.sum(self.belief.w*bad))
    def choose_probe(self,position):
        best=None;total=0;rejected=0
        for action in self.candidates(probe=True):
            total+=1
            x,v=self.belief.predictive(action)
            risk=self.risks(x,v,position,True)
            mean=float(np.sum(self.belief.w*x))
            # Limit probe movement in addition to workspace/speed chance constraint.
            big_move=float(np.sum(self.belief.w*(x>.045)))
            if risk>self.limits.risk or big_move>self.limits.risk:
                rejected+=1;continue
            score=self.belief.information_proxy(x,v)-10*mean
            if best is None or score>best.score:
                best=Decision(action,"probe","maximum_binned_predictive_entropy",risk,mean,score)
        if best is None or best.score<.08:
            return Decision(None,"skip_probe","no_informative_feasible_probe",candidate_count=total,rejected_count=rejected)
        best.candidate_count=total;best.rejected_count=rejected
        return best
    def choose_move(self,position):
        remaining=self.limits.goal-position
        if abs(remaining)<=self.limits.tolerance:
            return Decision(None,"stop","goal_within_tolerance")
        if remaining<0:
            return Decision(None,"abstain","cannot_pull_back")
        best=None;total=0;rejected=0
        for action in self.candidates():
            total+=1
            if self.mode=="nominal":
                x,v=predict(action,1.15,.25)
                risk=float(position+x>self.limits.workspace or v>self.limits.max_speed)
                cost=abs(float(x)-remaining);mean=float(x)
            else:
                x,v=self.belief.predictive(action)
                risk=self.risks(x,v,position)
                mean=float(np.sum(self.belief.w*x))
                # Penalize irrecoverable overshoot more than shortfall.
                error=x-remaining
                cost=float(np.sum(self.belief.w*(abs(error)+np.maximum(error,0)*.75)))
            if risk>self.limits.risk:
                rejected+=1;continue
            if best is None or cost<best.score:
                best=Decision(action,"move","minimum_expected_terminal_error",risk,mean,cost)
        if best is None or best.predicted_distance<.003 or best.score>=remaining:
            return Decision(None,"abstain","no_safe_beneficial_action",candidate_count=total,rejected_count=rejected)
        best.candidate_count=total;best.rejected_count=rejected
        return best
