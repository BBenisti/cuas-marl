# cuas-marl

Multi-agent reinforcement learning (MARL) for **counter-UAS (C-UAS) defense**:
coordinated defensive assets intercept an attacking drone swarm. The problem is
formalised as a cooperative POMDP.

> **Status: Phase 0 -- foundations.** The repository contains the architecture,
> configuration, and module skeletons. The environment and algorithms are
> implemented in later phases (see *Roadmap*).

## Design decisions

**Orchestration notebooks + `src/` package.** Notebooks contain only calls and
display logic; all the heavy logic lives in `src/cuas_marl/`, versioned and
testable. Rule: as soon as a cell exceeds ~15 lines of logic, it moves into the
package.

**Abstract fidelity first.** The project's contributions are at the *decision*
level (coordination, resource allocation, damage constraints), not at the
flight-control level. We therefore start from an abstract kinematic engine (fast
to iterate) behind a **standard PettingZoo interface**. Validation on a physics
simulator (gym-pybullet-drones) remains possible at the end of the project
without rewriting the agents.

**Reproducibility through configuration.** Each experiment is driven by a YAML
file in `configs/`, never by hard-coded parameters in a cell.

## Structure

```
cuas-marl/
├── notebooks/        # orchestration (load src/, display outputs)
├── src/cuas_marl/
│   ├── envs/         # PettingZoo interface + dynamics engine
│   ├── agents/       # qmix, mappo, networks
│   ├── training/     # training loop, buffers, logging
│   ├── eval/         # C-UAS metrics
│   └── viz/          # episode rendering, curves
├── configs/          # one YAML config per experiment
├── tests/
├── SPECIFICATION.md  # POMDP formalisation (reference document)
└── requirements.txt
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .          # install package + dependencies in editable mode
```

Editable installation lets notebooks `from cuas_marl... import ...` without any
`sys.path` hacking.

## Roadmap

- **Phase 0** -- Foundations: structure, config, logging. *(done)*
- **Phase 1** -- Environment: PettingZoo env + 2D kinematic engine, random-episode
  demo (notebook 01). *(done)*
- **Phase 2** -- Naive baseline: Independent Q-Learning (auto-engage, Double DQN,
  best-checkpoint, potential-based shaping). Beats random ~0.59 vs ~0.39
  (notebook 02 / `scripts/train_iql.py`). *(done)*
- **Phase 3** -- QMIX: coordinated baseline.
- **Phase 4** -- MAPPO + empirical QMIX vs. MAPPO ablation.
- **Phase 5** -- Contributions: constrained RL (collateral damage) and resource
  allocation (dynamic Weapon-Target Assignment).
- **Phase 6** -- Systematic evaluation, figures, documentation.

> Phase 1 is blocking: a poorly specified environment makes every later phase
> uninterpretable.
