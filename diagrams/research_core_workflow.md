# Research Core Workflow

This is the current supported workflow after stripping the project back to the
MuJoCo research core.

```mermaid
flowchart TD
    setup["Set up Python environment<br/>requirements.txt + .venv"]
    verify["Verify core stack<br/>./scripts/verify_stack.sh"]
    smoke["Smoke rollout<br/>./scripts/run_phase3_smoke.sh"]
    inspect["Inspect reward and state traces<br/>torso height, upright, contacts, reward terms"]
    tune["Tune model/env/reward<br/>env.py + humanoid.xml + policy_interface.py"]
    train["Train one PPO checkpoint<br/>./scripts/run_phase3_ppo.sh"]
    evaluate["Evaluate checkpoint<br/>./scripts/evaluate_learned_policy.sh"]
    view["View behavior<br/>./scripts/play_policy.sh"]
    decision{"Standing baseline stable?"}
    archive["Keep checkpoint and notes<br/>artifacts/ + evaluation JSON"]
    command["Fixed low-speed command<br/>0.06 m/s, zero yaw"]
    command_gate{"Survives and tracks?"}
    next_speed["Try the next controlled speed"]

    setup --> verify --> smoke --> inspect --> decision
    decision -- "No" --> tune --> smoke
    decision -- "Maybe" --> train --> evaluate --> view --> decision
    decision -- "Yes" --> archive --> command --> evaluate
    evaluate --> command_gate
    command_gate -- "No" --> tune
    command_gate -- "Yes" --> next_speed
```

## How To Read It

The loop starts with smoke rollouts, not training. A zero-action rollout tells us
whether the model, reset, contacts, and reward terms are basically sane before
we ask PPO to solve anything.

Training is deliberately a single-checkpoint experiment. If evaluation shows
short episodes, high fall rate, or strange torso height/upright values, the next
move is to inspect the environment again instead of adding more orchestration.

Viewer playback is for understanding failure modes. It is not the success
criterion by itself; the evaluator remains the source of repeatable metrics.
