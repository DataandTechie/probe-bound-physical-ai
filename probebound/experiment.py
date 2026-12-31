"""Paired counterfactual evaluation: every policy faces the same hidden worlds."""
from dataclasses import asdict
import numpy as np
from .physics import Limits, World
from .policy import Policy

def run_episode(mass,mu,seed,mode,limits=Limits(),max_moves=3):
    world=World(mass,mu,seed,limits)
    policy=Policy(limits,mode)
    log=[];position=0.;stop_reason="step_budget";model_mismatch=False
    initial=policy.belief.summary()
    def apply(decision):
        nonlocal position,model_mismatch
        row=asdict(decision)
        row["belief_before"]=policy.belief.summary()
        if decision.action is not None:
            obs=world.execute(decision.action)
            position=obs.position
            row["observation"]=asdict(obs)
            if mode!="nominal" and not policy.belief.update(decision.action,obs):
                model_mismatch=True
                row["model_mismatch"]=True
            row["belief_after"]=policy.belief.summary()
        log.append(row)
        return decision.action is not None
    if mode=="active":
        for _ in range(3):
            if abs(position-limits.goal)<=limits.tolerance: break
            if not apply(policy.choose_probe(position)) or model_mismatch: break
    for _ in range(max_moves):
        if model_mismatch:
            stop_reason="model_mismatch";break
        d=policy.choose_move(position)
        if not apply(d):
            stop_reason=d.reason;break
        # Nominal baseline is deliberately non-identifying but receives position feedback.
    violations=sum(x["violation"] for x in world.trace)
    actual=world.position
    return {"seed":seed,"mode":mode,"truth":{"mass":mass,"mu":mu},"final_position":actual,
            "error":abs(actual-limits.goal),"success":abs(actual-limits.goal)<=limits.tolerance and not violations,
            "violation":bool(violations),"max_speed":max((x["peak_speed"] for x in world.trace),default=0.),
            "actions":len(world.trace),"abstained":model_mismatch or any(r["kind"]=="abstain" for r in log),
            "model_mismatch":model_mismatch,"max_moves":max_moves,
            "stop_reason":stop_reason,"initial_belief":initial,"final_belief":policy.belief.summary(),
            "decisions":log,"physics":world.trace}

def benchmark(n=36,seed=37,max_moves=3):
    rng=np.random.default_rng(seed)
    worlds=[(float(rng.uniform(.65,1.65)),float(rng.uniform(.10,.40))) for _ in range(n)]
    runs=[run_episode(m,mu,seed+i,mode,max_moves=max_moves) for i,(m,mu) in enumerate(worlds)
          for mode in ("active","robust","nominal")]
    results={}
    for mode in ("active","robust","nominal"):
        group=[r for r in runs if r["mode"]==mode]
        results[mode]={"episodes":n,"safe_successes":sum(r["success"] for r in group),
                       "violations":sum(r["violation"] for r in group),
                       "abstentions":sum(r["abstained"] for r in group),
                       "mean_abs_error_cm":round(100*float(np.mean([r["error"] for r in group])),3),
                       "mean_actions":round(float(np.mean([r["actions"] for r in group])),3),
                       "mean_entropy_reduction_bits":round(float(np.mean([r["initial_belief"]["entropy_bits"]-r["final_belief"]["entropy_bits"] for r in group])),3)}
    return {"seed":seed,"max_moves":max_moves,"limits":asdict(Limits()),"modes":results},runs
