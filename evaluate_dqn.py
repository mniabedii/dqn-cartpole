import gymnasium as gym

from agent import select_action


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

            if verbose:
                if terminated and truncated:
                    reason = "terminated and truncated"
                elif terminated:
                    reason = "terminated"
                else:
                    reason = "truncated"
                print(f"Episode {episode + 1}: reward={total_reward:.0f} ({reason})")
    finally:
        env.close()
        model.train(was_training)

    return episode_rewards
