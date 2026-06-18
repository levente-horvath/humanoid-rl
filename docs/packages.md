# Active Package Layout

The active research core lives in one package:

- `src/humanoid_rl`: MuJoCo model, Gymnasium environment, PPO trainer, evaluator

Historical ROS/Gazebo packages may still exist in older commits, but they are
not part of the supported workflow after the research-core reset. The current
project should mature the MuJoCo environment first, then decide whether a ROS or
Gazebo layer is worth reintroducing.

## Supported Files

- `src/humanoid_rl/humanoid_rl/models/humanoid.xml`
- `src/humanoid_rl/humanoid_rl/env.py`
- `src/humanoid_rl/humanoid_rl/gait.py`
- `src/humanoid_rl/humanoid_rl/policy_interface.py`
- `src/humanoid_rl/humanoid_rl/train.py`
- `src/humanoid_rl/humanoid_rl/train_ppo.py`
- `src/humanoid_rl/humanoid_rl/evaluate_policy.py`
- `src/humanoid_rl/humanoid_rl/evaluate_reference_gait.py`
- `src/humanoid_rl/humanoid_rl/perturbation_sweep.py`
- `src/humanoid_rl/humanoid_rl/play_policy.py`
- `src/humanoid_rl/test/`

## Supported Scripts

- `scripts/bootstrap_ubuntu_24_04.sh`
- `scripts/source_env.sh`
- `scripts/verify_stack.sh`
- `scripts/check_foundations.sh`
- `scripts/run_phase3_smoke.sh`
- `scripts/run_phase3_ppo.sh`
- `scripts/evaluate_learned_policy.sh`
- `scripts/evaluate_reference_gait.sh`
- `scripts/evaluate_perturbation_sweep.sh`
- `scripts/play_policy.sh`
