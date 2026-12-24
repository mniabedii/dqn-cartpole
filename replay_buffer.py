import random
from collections import deque, namedtuple

Transition = namedtuple(
    "Transition",
    ["state", "action", "reward", "next_state", "terminated", "truncated"],
)


class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, terminated, truncated):
        transition = Transition(
            state.copy(), action, reward, next_state.copy(), terminated, truncated
        )
        self.buffer.append(transition)

    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)

    def __len__(self):
        return len(self.buffer)
