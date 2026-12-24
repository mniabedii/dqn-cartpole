import gymnasium as gym
from statistics import mean, stdev

env = gym.make("CartPole-v1")
env.action_space.seed(42)

episode_rewards = []

for episode in range(100):
    state, info = env.reset(seed=42 + episode)
    total_reward = 0.0
    done = False

    while not done:
        action = env.action_space.sample()
        next_state, reward, terminated, truncated, info = env.step(action)

        total_reward += reward
        state = next_state
        done = terminated or truncated

    episode_rewards.append(total_reward)

env.close()

print("Episodes:", len(episode_rewards))
print(f"Mean reward: {mean(episode_rewards):.2f}")
print(f"Standard deviation: {stdev(episode_rewards):.2f}")
print("Minimum reward:", min(episode_rewards))
print("Maximum reward:", max(episode_rewards))
