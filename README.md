# DQN CartPole

A Deep Q-Network (DQN) implementation for Gymnasium's standard `CartPole-v1` environment, using PyTorch.

![Trained DQN balancing the pole for 500 steps](assets/cartpole-dqn.gif)

A evaluation episode from the 40,000-step model trained with seed 42. The agent achieves the maximum reward of 500 using evaluation seed 3000, reaching the time limit without termination.


## Setup

```bash
uv sync
```

## Run

```bash
uv run python random_agent.py
uv run python evaluate_random.py
uv run python training.py
uv run python evaluate_seeds.py
```

- `random_agent.py`: watch an untrained random agent.
- `evaluate_random.py`: measure the random-agent baseline over 100 episodes.
- `training.py`: train DQN and evaluate both the final policy and the best validation checkpoint. Edit the settings at the top of the file; set `RENDER = True` to watch the best checkpoint's evaluation.
- `evaluate_seeds.py`: repeat training with independent seeds and compare the final and best-validation policies across the same test episodes.

Models remain in memory and evaluation results are printed to the console. The best checkpoint is an independent copy of the network selected by its mean validation reward. Training runs for the full step budget.

## Implementation

| File | Purpose |
|---|---|
| `explore.py` | Inspect the environment and its transitions |
| `dqn.py` | Fully connected Q-network with architecture 4 → 128 → 128 → 2 |
| `agent.py` | Epsilon-greedy action selection |
| `replay_buffer.py` | Store and randomly sample experiences |
| `learning.py` | Bellman targets, Smooth L1 loss, and gradient updates |
| `training.py` | Environment interaction, training, target-network updates, periodic validation, and best-checkpoint selection |
| `evaluate_dqn.py` | Greedy policy evaluation |
| `evaluate_seeds.py` | Compare final and best-validation policies over independent training seeds |

The agent uses experience replay, a separate target network, linear epsilon decay, and the Adam optimizer. Training is limited by the number of environment interactions rather than episodes. A genuine termination ends bootstrapping; a time-limit truncation alone does not.
