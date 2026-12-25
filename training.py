import random
from copy import deepcopy
from statistics import mean

import gymnasium as gym
import torch

from agent import select_action
from dqn import DQN
from evaluate_dqn import evaluate_policy
from learning import optimize_model
from replay_buffer import ReplayBuffer

# Training settings
SEED = 42
MAX_STEPS = 40_000
GAMMA = 0.99
LEARNING_RATE = 0.001
BATCH_SIZE = 64
BUFFER_CAPACITY = 10_000
LEARNING_STARTS = 1_000
TARGET_UPDATE_INTERVAL = 250
EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_DECAY_STEPS = 10_000

# Evaluation settings
VALIDATION_INTERVAL = 5_000
VALIDATION_EPISODES = 10
VALIDATION_SEED = 2000
TEST_EPISODES = 3
TEST_SEED = 3000
RENDER = True


def get_epsilon(step):
    progress = min(step / EPSILON_DECAY_STEPS, 1.0)
    return EPSILON_START + progress * (EPSILON_END - EPSILON_START)


def train(max_steps, seed):
    if max_steps <= 0:
        raise ValueError("max_steps must be positive")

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
    episode = 0
    episode_rewards = []
    best_model = None
    best_validation_score = float("-inf")
    best_step = 0

    while steps < max_steps:
        state, info = env.reset(seed=seed if episode == 0 else None)
        total_reward = 0.0
        done = False

        while not done and steps < max_steps:
            epsilon = get_epsilon(steps)
            action = select_action(policy_net, state, env.action_space, epsilon)
            next_state, reward, terminated, truncated, info = env.step(action)

            replay_buffer.push(state, action, reward, next_state, terminated, truncated)
            steps += 1

            if steps >= LEARNING_STARTS:
                optimize_model(
                    policy_net, target_net, optimizer, replay_buffer, BATCH_SIZE, GAMMA
                )

            if steps % TARGET_UPDATE_INTERVAL == 0:
                target_net.load_state_dict(policy_net.state_dict())

            total_reward += reward
            state = next_state
            done = terminated or truncated

            if steps % VALIDATION_INTERVAL == 0 or steps == max_steps:
                rewards = evaluate_policy(
                    policy_net, VALIDATION_EPISODES, VALIDATION_SEED
                )
                validation_score = mean(rewards)

                if validation_score > best_validation_score:
                    best_validation_score = validation_score
                    best_model = deepcopy(policy_net)
                    best_step = steps

                print(
                    f"Validation | steps={steps:6d} | mean reward={validation_score:6.2f}",
                    flush=True,
                )

        if done:
            episode += 1
            episode_rewards.append(total_reward)
            if episode == 1 or episode % 20 == 0:
                print(
                    f"Episode {episode:3d} | reward={total_reward:5.0f} | "
                    f"mean(20)={mean(episode_rewards[-20:]):6.2f} | epsilon={epsilon:.3f}",
                    flush=True,
                )

    env.close()
    print(f"Training finished after {steps} steps and {episode} completed episodes.")
    print(f"Best validation: {best_validation_score:.2f} at step {best_step}")
    return policy_net, best_model


if __name__ == "__main__":
    final_model, best_model = train(MAX_STEPS, SEED)
    rewards = evaluate_policy(
        final_model, TEST_EPISODES, TEST_SEED, verbose=True
    )
    print(f"Final evaluation mean reward: {mean(rewards):.2f}")

    rewards = evaluate_policy(
        best_model, TEST_EPISODES, TEST_SEED, render=RENDER, verbose=True
    )
    print(f"Best checkpoint evaluation mean reward: {mean(rewards):.2f}")
