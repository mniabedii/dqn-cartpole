import torch
from torch.nn import functional as F


def calculate_targets(target_net, next_states, rewards, terminated, gamma):
    with torch.no_grad():
        next_q_values = target_net(next_states).max(dim=1).values
        targets = rewards + gamma * next_q_values * (~terminated)

    return targets


def optimize_model(policy_net, target_net, optimizer, replay_buffer, batch_size, gamma):
    if len(replay_buffer) < batch_size:
        return None

    batch = replay_buffer.sample(batch_size)

    states = torch.stack([torch.as_tensor(t.state, dtype=torch.float32) for t in batch])
    actions = torch.tensor([t.action for t in batch], dtype=torch.int64).unsqueeze(1)
    rewards = torch.tensor([t.reward for t in batch], dtype=torch.float32)
    next_states = torch.stack(
        [torch.as_tensor(t.next_state, dtype=torch.float32) for t in batch]
    )
    terminated = torch.tensor([t.terminated for t in batch], dtype=torch.bool)

    current_q_values = policy_net(states).gather(1, actions).squeeze(1)
    target_q_values = calculate_targets(
        target_net, next_states, rewards, terminated, gamma
    )

    loss = F.smooth_l1_loss(current_q_values, target_q_values)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return loss.item()
