"""Replay memory implementation (port of buffer.jl). Stored column-wise as rows here."""
import numpy as np


class ReplayBuffer:
    def __init__(self, mem_size, state_size, action_size):
        self.mem_size = mem_size
        self.mem_cntr = 0
        self.state_mem = np.zeros((mem_size, state_size), dtype=np.float32)
        self.action_mem = np.zeros((mem_size, action_size), dtype=np.float32)
        self.reward_mem = np.zeros(mem_size, dtype=np.float32)
        self.terminated_mem = np.zeros(mem_size, dtype=bool)
        self.next_state_mem = np.zeros((mem_size, state_size), dtype=np.float32)

    def store_transition(self, state, action, reward, terminate, next_state):
        indx = self.mem_cntr % self.mem_size
        self.state_mem[indx] = np.asarray(state).reshape(-1)
        self.action_mem[indx] = np.asarray(action).reshape(-1)
        self.reward_mem[indx] = reward
        self.terminated_mem[indx] = terminate
        self.next_state_mem[indx] = np.asarray(next_state).reshape(-1)
        self.mem_cntr += 1

    # !!! Only sample batch_size after you have stored at least a batch_size number of transitions
    def sample(self, batch_size, rng=np.random):
        max_mem = min(self.mem_cntr, self.mem_size)
        idx = rng.choice(max_mem, batch_size, replace=False)
        return (self.state_mem[idx], self.action_mem[idx], self.reward_mem[idx],
                self.terminated_mem[idx], self.next_state_mem[idx])
