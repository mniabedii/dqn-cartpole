import random

import torch


def select_action(model, state, action_space, epsilon):
    if not 0.0 <= epsilon <= 1.0:
        raise ValueError("epsilon must be between 0 and 1")

    if epsilon > 0.0 and random.random() < epsilon:
        return int(action_space.sample())

    state_tensor = torch.as_tensor(state, dtype=torch.float32)

    with torch.no_grad():
        q_values = model(state_tensor)

    return q_values.argmax().item()
