import argparse
from pathlib import Path
from statistics import mean, stdev

import gymnasium as gym
import torch

from agent import select_action
from dqn import DQN


def evaluate_policy(model, episodes, seed, render=False, verbose=False):
    was_training = model.training
    model.eval()

    env = gym.make("CartPole-v1", render_mode="human" if render else None)
    episode_rewards = []

    try:
        for episode in range(episodes):
            state, info = env.reset(seed=seed + episode)
            total_reward = 0.0
            done = False

            while not done:
                action = select_action(model, state, env.action_space, epsilon=0.0)
                state, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                done = terminated or truncated

            episode_rewards.append(total_reward)
            if terminated and truncated:
                reason = "terminated and truncated"
            elif terminated:
                reason = "terminated"
            else:
                reason = "truncated"

            if verbose:
                print(f"Episode {episode + 1}: reward={total_reward:.0f} ({reason})")
    finally:
        env.close()
        model.train(was_training)

    return episode_rewards


def evaluate(checkpoint, episodes, seed, render):
    torch.set_num_threads(1)

    model = DQN()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    episode_rewards = evaluate_policy(model, episodes, seed, render, verbose=True)

    print(f"Mean reward: {mean(episode_rewards):.2f}")
    if episodes > 1:
        print(f"Standard deviation: {stdev(episode_rewards):.2f}")
    print(f"Minimum reward: {min(episode_rewards):.0f}")
    print(f"Maximum reward: {max(episode_rewards):.0f}")

    return episode_rewards


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("runs/seed-42/model.pt")
    )
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()

    if args.episodes <= 0:
        parser.error("--episodes must be positive")

    evaluate(args.checkpoint, args.episodes, args.seed, args.render)
