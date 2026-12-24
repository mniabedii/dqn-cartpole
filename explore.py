import gymnasium as gym

env = gym.make("CartPole-v1")

print(env.observation_space)
print(env.action_space)

state, info = env.reset(seed=42)
print("Initial state:", state)

action = 1

next_state, reward, terminated, truncated, info = env.step(action)

print("Next state:", next_state)
print("Reward:", reward)
print("Terminated:", terminated)
print("Truncated:", truncated)

env.close()
