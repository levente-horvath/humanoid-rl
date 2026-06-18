# Humanoid RL

Humanoid RL is a small research project for teaching a simplified humanoid
robot to stand, walk, and recover from pushes in simulation.

The controller combines a hand-designed walking reference with a reinforcement
learning policy. The reference gait provides a reasonable starting motion, and
PPO learns small residual corrections for balance, foot placement, and recovery.

![Humanoid robot walking in MuJoCo](docs/assets/humanoid-walking.png)

## Tech Stack

- Python
- MuJoCo for robot physics and visualization
- Gymnasium for the reinforcement learning environment
- Stable-Baselines3 and PyTorch for PPO training
- NumPy for control and evaluation utilities
- Pytest for automated tests

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Ubuntu 24.04 users can use the included bootstrap script:

```bash
./scripts/bootstrap_ubuntu_24_04.sh
source ./scripts/source_env.sh
./scripts/verify_stack.sh
```

## Watch the Latest Policy

```bash
./scripts/play_policy.sh \
  --model-path artifacts/ppo_recovery_window_best.zip \
  --command-x 0.03 \
  --action-mode structured \
  --action-scale 0.10 \
  --steps 1000 \
  --disturbance-force-scale 25 \
  --disturbance-start-step 100 \
  --disturbance-duration-steps 5 \
  --hold-open
```

The robot begins walking, receives one horizontal push at step 100, and then
attempts to recover. On macOS the playback script automatically uses MuJoCo's
required `mjpython` launcher.

## Train and Evaluate

Start a small PPO run:

```bash
./scripts/run_phase3_ppo.sh \
  --command-x 0.03 \
  --action-mode structured \
  --total-timesteps 10000 \
  --model-out artifacts/ppo_experiment
```

Evaluate a checkpoint over seeded episodes:

```bash
./scripts/evaluate_learned_policy.sh \
  --model-path artifacts/ppo_experiment.zip \
  --command-x 0.03 \
  --action-mode structured \
  --episodes 100
```

## Project Layout

- `src/humanoid_rl/humanoid_rl/env.py`: environment, rewards, and gait controller
- `src/humanoid_rl/humanoid_rl/models/humanoid.xml`: MuJoCo robot model
- `src/humanoid_rl/humanoid_rl/train_ppo.py`: PPO training entry point
- `src/humanoid_rl/humanoid_rl/evaluate_policy.py`: seeded policy evaluation
- `src/humanoid_rl/humanoid_rl/play_policy.py`: visual playback
- `scripts/`: setup, training, evaluation, and playback commands
- `docs/`: research notes and joint documentation

## Development Note

ChatGPT Codex was used during development for code implementation, debugging,
experimentation, and documentation.
