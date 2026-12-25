import argparse
import csv
import json
import random
from pathlib import Path
from statistics import mean

import gymnasium as gym
import torch

from agent import select_action
from dqn import DQN
from learning import optimize_model
from replay_buffer import ReplayBuffer

GAMMA = 0.99
LEARNING_RATE = 0.001
BATCH_SIZE = 64
BUFFER_CAPACITY = 10_000
LEARNING_STARTS = 1_000
TARGET_UPDATE_INTERVAL = 250
EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_DECAY_STEPS = 10_000


def get_epsilon(step):
    progress = min(step / EPSILON_DECAY_STEPS, 1.0)
    return EPSILON_START + progress * (EPSILON_END - EPSILON_START)


def train(episodes, seed, output_dir):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)

    env = gym.make("CartPole-v1")
    env.action_space.seed(seed)

    policy_net = DQN()
    target_net = DQN()
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = torch.optim.Adam(policy_net.parameters(), lr=LEARNING_RATE)
    replay_buffer = ReplayBuffer(BUFFER_CAPACITY)

    steps = 0
    episode_rewards = []
    metrics = []

    for episode in range(episodes):
        state, info = env.reset(seed=seed if episode == 0 else None)
        total_reward = 0.0
        losses = []
        done = False

        while not done:
            epsilon = get_epsilon(steps)
            action = select_action(policy_net, state, env.action_space, epsilon)
            next_state, reward, terminated, truncated, info = env.step(action)

            replay_buffer.push(state, action, reward, next_state, terminated, truncated)
            steps += 1

            if steps >= LEARNING_STARTS:
                loss = optimize_model(
                    policy_net, target_net, optimizer, replay_buffer, BATCH_SIZE, GAMMA
                )
                if loss is not None:
                    losses.append(loss)

            if steps % TARGET_UPDATE_INTERVAL == 0:
                target_net.load_state_dict(policy_net.state_dict())

            total_reward += reward
            state = next_state
            done = terminated or truncated

        episode_rewards.append(total_reward)
        recent_mean = mean(episode_rewards[-20:])
        metrics.append(
            {
                "episode": episode + 1,
                "reward": total_reward,
                "mean_reward_20": recent_mean,
                "epsilon": epsilon,
                "steps": steps,
                "mean_loss": mean(losses) if losses else None,
            }
        )

        if episode == 0 or (episode + 1) % 20 == 0 or episode + 1 == episodes:
            print(
                f"Episode {episode + 1:3d} | reward={total_reward:5.0f} | "
                f"mean(20)={recent_mean:6.2f} | epsilon={epsilon:.3f}",
                flush=True,
            )

    env.close()

    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(policy_net.state_dict(), output_dir / "model.pt")

    with (output_dir / "metrics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=metrics[0].keys())
        writer.writeheader()
        writer.writerows(metrics)

    config = {
        "environment": "CartPole-v1",
        "seed": seed,
        "episodes": episodes,
        "gamma": GAMMA,
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "buffer_capacity": BUFFER_CAPACITY,
        "learning_starts": LEARNING_STARTS,
        "target_update_interval": TARGET_UPDATE_INTERVAL,
        "epsilon_start": EPSILON_START,
        "epsilon_end": EPSILON_END,
        "epsilon_decay_steps": EPSILON_DECAY_STEPS,
    }
    with (output_dir / "config.json").open("w") as file:
        json.dump(config, file, indent=2)

    print(f"Saved trained model and metrics to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    if args.episodes <= 0:
        parser.error("--episodes must be positive")

    output_dir = args.output_dir or Path("runs") / f"seed-{args.seed}"
    train(args.episodes, args.seed, output_dir)
