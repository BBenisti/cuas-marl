# Specification -- Counter-UAS (C-UAS) Defense POMDP

> **Reference document / decision record.** Sections 1-12 record settled decisions.
> Section 14 lists what remains (empirical calibration only). Quantities are in
> normalised arena units, never literal kilometres (Section 13).

## 1. Scenario

Defense of a populated civilian area against a **massive swarm** of attacking
drones. Mobile, dispersed interceptors neutralise incoming threats before they
reach the civilian area, while minimising collateral damage. A single interceptor
can neutralise **several** drones, so being outnumbered is the **intended operating
regime, not a failure condition**. The only failure is a threat reaching the
civilian area. Difficulty is therefore spatio-temporal, not a kill-count cap:
- you cannot be everywhere at once (positioning time vs. omnidirectional threats);
- an engagement **cadence** (cooldown between shots) caps local clear-out rate;
- (Phase 5) **finite, heterogeneous resources** (ammunition) add a real cost.
Saturation = more threats arriving in a spatio-temporal window than the units can
service given these limits. Prioritisation (which threat first) keeps its meaning.

## 2. Framework

Partially observable Markov game, cooperative on the defense side; only defenders
learn. Tuple < N, S, {O_i}, {A_i}, P, R, gamma >, with P the abstract 2D kinematic
engine (Phase 1) and R a shared team reward.

## 3. Map and protected area

- 2D continuous arena (normalised units).
- A single **extended civilian area** to protect (a disk in 2D; a half-sphere in a
  future 3D variant), threatened from any direction. Multiple centres = later extension.

## 4. Defenders (interceptors)

- **Mobile**, **dispersed**; each carries its own circular **coverage footprint**
  centred on itself, moving with it. The footprint is the interceptor's, not the
  civilian area's.
- Two distinct radii, with **detection >> engagement**: the detection radius (what
  it *sees*) is markedly larger than the engagement radius (what it can *neutralise*).
  This gap is what creates partial observability and makes anticipation/positioning
  learnable -- the agent sees threats before it can act on them.
- Per-defender capabilities: position, velocity, max speed, detection radius,
  engagement radius, cooldown, ammunition. **Baseline (Phases 1-4): homogeneous**
  (one profile, fields present but identical). Multi-kill allowed; limited by
  cooldown, with generous ammunition.
- **Phase 5: heterogeneous, layered defense in depth.** The number of layers is a
  **configuration parameter** (a list of interceptor profiles), not hard-coded.
  A 3-layer and an Israeli-inspired 4-layer preset are both just configs. Longer
  range pairs with higher max speed via a configurable `speed = f(range)`;
  effective per-threat response time is emergent. Finite, heterogeneous ammunition
  turns "which interceptor, which round, which target" into the WTA problem.
  The layered handoff is **emergent** (learned from reward), never scripted.

## 5. Attackers (scripted swarm)

- **Scripted threats**, not RL agents. Spawn at the arena boundary from varied
  positions/headings, move toward the civilian area at varied speeds.
- Baseline behaviour: straight-line-to-target + noise. **Swarm size = primary
  difficulty parameter.** (Evasive/adversarial attackers = later extension.)

## 6. Observation space O_i (partial observability)

Per defender: own state (position, ammo, cooldown, capabilities); the civilian area
(relative position); threats **within the detection radius** (relative position and
velocity), as a fixed-size padded/masked list; nearest allies (relative position).

## 7. Action space A_i

**Discrete** in the baseline. In the baseline, engagement is **automatic** when a
threat enters the engagement radius (`engagement_mode: auto`), so the action is
movement-only (9 options) and the agent learns positioning/coordination. The
explicit engage decision (`engagement_mode: explicit`) returns in Phase 5, where
choosing whether/what to engage under finite heterogeneous resources is the WTA
contribution. **Continuous** movement is introduced in Phase 4 for MAPPO.

## 8. Dynamics and interception model

Per step: defenders move or engage; cooldowns decrement; engagements resolve;
threats advance; leaks are checked. A threat is neutralised iff it is **within the
engagement radius AND the defender explicitly engages AND a success roll passes**
(probability `p_hit`). Engagement is a learned choice, never automatic.

## 9. Reward R (cooperative, shared, spatial)

Civilian defense makes *where/how* you intercept matter as much as *whether*.
**Strict priority ordering**, calibrated empirically (notebook 01):
1. A threat reaching the civilian area -> **dominant** penalty (an order of
   magnitude above everything else; the policy must never trade a leak for a gain).
2. Interception reward **graded by interception distance**: the farther from the
   civilian area a threat is stopped, the larger the reward (less debris risk).
   Implemented directly in v0; the principled refinement to avoid reward hacking is
   **potential-based reward shaping** (Ng, Harada & Russell, 1999), which preserves
   the optimal policy -- planned, not yet in v0.
3. Debris penalty for intercepting over/near the civilian area -- strictly **less**
   than a leak (a debris-causing intercept still beats letting the drone through).
4. Small per-shot and per-step costs (efficiency; matter most in Phase 5).
Illustrative relative magnitudes (ratios, not literal values; tuned later):
leak ~ -100, intercept ~ +2..+10 by distance, debris ~ -20, per shot ~ -0.1.

**Phase 5:** the debris/collateral term migrates from a penalty to an explicit
**constraint** (Lagrangian / CPO) -- the constrained-RL contribution.

## 10. Termination

All threats neutralised (success); `max_steps` reached (truncation); optional leak
threshold (failure). Defenders are not destroyed in v0 (N constant).

## 11. Evaluation metrics (-> eval/metrics.py)

Interception rate; leakage (threats reaching the area); collateral/debris incidents;
mean interception distance from the area; resource cost; robustness vs. swarm size.

## 12. Phasing

Phases 1-4 on the **homogeneous** problem (clean IQL, QMIX, MAPPO baselines).
Phase 5 turns on **heterogeneity** (layered defense in depth) and the
collateral-damage **constraint**, at constant architecture, so effects are clean.

## 13. Units and scale (no literal kilometres)

The image that inspired the layers is **anti-ballistic** (range x34 across systems);
our threat is **drones**, a far more compressed regime. What governs RL difficulty
is **dimensionless ratios**, not kilometres:
- interceptor speed / threat speed ~ **1.5-2** (the key one: <1 is unsolvable);
- detection / engagement **>> 1** (the anticipation window);
- detection / arena (the warning time).
The simulation runs in **normalised units** (neural nets want inputs ~[-1,1]); a
physical label (1 unit ~ 0.3-0.5 km, i.e. a ~30-50 km arena) is documentation only.
Starting values (calibrated in notebook 01): arena 100x100; civilian disk radius ~10;
detection ~25-30; engagement ~8-10; threat speed ~0.3-0.4; interceptor speed ~0.5-0.7;
max_steps ~200.

## 14. Open (empirical calibration only)

Exact arena/zone sizes, reward weights, R_det/R_eng values, swarm size -- all tuned
empirically against notebook 01 once the environment runs.
