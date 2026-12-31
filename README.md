# ProbeBound

**Physical AI that learns by touching, not just looking.** An experimental
belief-space controller for moving a visually indistinguishable slider whose
mass and friction are unknown. It selects informative, bounded probe actions,
updates a physical belief, and plans a placement with an explicit risk budget.

![Paired one-placement benchmark](benchmark/one-move/benchmark.png)

The project is simulation-only. It does not control real hardware and does not
provide a certified safety controller.

## Quick start

Python 3.10+, NumPy and Matplotlib. CPU only; no model weights or external APIs.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
probebound episode --mass 1.3 --mu .27 --mode active
probebound benchmark --episodes 36 --seed 37 --max-moves 1 --out out/one-move
probebound benchmark --episodes 36 --seed 37 --max-moves 3 --out out/feedback
python -m unittest discover -s tests -v
```

The CLI produces measured metrics, a full JSON replay and a comparison plot.
In each paired evaluation, all policies face the same sampled hidden physical
parameters. The policy gets only noisy displacement, velocity and position
measurements, not true mass or friction.

## How it works

```mermaid
flowchart LR
    B[Mass and friction belief] --> P[Enumerate force pulses]
    P --> R[Predict speed and displacement]
    R --> C{Risk within budget?}
    C -->|No| Z[Reject candidate]
    C -->|Yes| S[Choose probe or terminal move]
    S --> W[Simulated contact and coast]
    W --> O[Noisy motion observation]
    O --> U[Bayesian posterior]
    U --> B
    U --> Q[Stop on model mismatch]
```

The 1-D simulator models a positive force pulse followed by coast to rest.
Kinetic and static Coulomb friction are used; static friction is 1.18 times
kinetic friction. For mass m, coefficient μ, pulse force F and duration T,
acceleration after overcoming static friction is a = F/m - μg.
Peak velocity is aT; terminal displacement is aT²/2 + (aT)²/(2μg).
A force insufficient to break static friction causes no movement.

- **Belief:** a normalized 25 × 31 discrete posterior over mass and friction,
  updated using Gaussian likelihoods from displacement and velocity.
- **Probe:** information proxy from binned predictions, minus travel penalty.
  Probe actions are rejected if predicted probability of excessive movement
  or speed exceeds the configured risk budget.
- **Placement:** minimize expected terminal error with extra overshoot penalty
  under the posterior chance constraint. If no beneficial feasible move
  exists, abstain. Observations incompatible with every grid point stop the episode.
- **Trace:** record candidate counts, rejections, selected action, predicted
  risk, posterior intervals and actual simulated outcome for each action.

Defaults: 8 N actuator cap, 0.8 m/s peak speed limit, 40 cm workspace,
25 ± 2.5 cm goal, 2% model-predicted violation budget.

## Results

36 paired simulated worlds; seed 37, randomly sampled mass 0.65–1.65 kg
and kinetic friction 0.10–0.40, including off-grid parameters. The model
and simulator share the same physics assumptions, so this is not a test of
real-world generalization.

**One final placement action allowed** (active policy can perform up to 3
additional small probes beforehand):

| Controller | Safe successes | Episodes violating bounds | Mean absolute error |
| --- | ---: | ---: | ---: |
| Nominal model, no identification | 0/36 | 22/36 | 51.65 cm |
| Posterior risk constraint, no dedicated probes | 0/36 | 0/36 | 18.18 cm |
| Active identification + risk constraint | 35/36 | 0/36 | 0.73 cm |

**Three corrective placement moves allowed:**

| Controller | Safe successes | Violations | Mean actions |
| --- | ---: | ---: | ---: |
| Nominal | 2/36 | 22/36 | 1.64 |
| Posterior feedback only | 36/36 | 0/36 | 2.14 |
| Active identification | 36/36 | 0/36 | 4.03 |

The stronger posterior-feedback baseline eliminates the active policy's success
advantage when multiple moves are permitted, using fewer actions. Dedicated
probes matter here under the one-placement constraint, not universally.
The nominal baseline is intentionally simple and its severe overshoots expose
model mismatch. Bounds are measured outcomes, not physically enforced hard stops.

See [one-placement metrics](benchmark/one-move/metrics.json),
[feedback metrics](benchmark/metrics.json) and
[paired replay example](benchmark/paired-example.json).

## Scope and next steps

The project is a transparent original synthesis of established system
identification and belief-space planning ideas, not a claim of novel
robotics research. The related paper [Same Look, Different Physics: Active
Online Physical Identification for Precise Manipulation](https://arxiv.org/abs/2612.07122)
also investigates active identification in visually ambiguous manipulation.
ProbeBound differentiates itself as a minimal, inspectable uncertainty and
counterfactual-replay testbed with explicit baselines.

The entropy score is a noisy-bin approximation, not exact expected information
gain. The chance constraint depends on the prior grid, noise model, and
dynamics; an incorrectly specified posterior can be overconfident. Detecting
grossly incompatible observations is not a guarantee of out-of-distribution
detection or safety. The simulator is 1-D, starts each pulse at rest, assumes
known gravity and static/kinetic ratio, and excludes deformation, contact
geometry, sensing latency and actuator dynamics. Real hardware requires
independent safety systems, validated sensing, emergency stops, and supervised
testing. MuJoCo/ROS integration and real data are future work, not implemented.
