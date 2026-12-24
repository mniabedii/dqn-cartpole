import gymnasium as gym

env = gym.make("CartPole-v1", render_mode="human")  # visual simulation
state, info = env.reset()

total_reward = 0.0
done = False

while not done:
    action = env.action_space.sample()
    next_state, reward, terminated, truncated, info = env.step(action)

    total_reward += reward
    state = next_state
    done = terminated or truncated

print("Total reward:", total_reward)
env.close()
