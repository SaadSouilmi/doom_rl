import random

import gymnasium as gym
import numpy as np
import tinygrad as tg
import tqdm

class QNet:
    def __init__(self) -> None:
        self.fc1 = tg.nn.Linear(4, 32)
        self.fc2 = tg.nn.Linear(32, 2)

    def __call__(self, x: tg.Tensor) -> tg.Tensor:
        x = self.fc1(x)
        x = x.leaky_relu()
        x = self.fc2(x)
        return x

class Agent:
    def __init__(
        self, 
        discount_factor: float = 0.9, 
        batch_size:      int   = 16,
        epsilon:         float = 0.1,
        epsilon_decay:   float = 0.9996,
        epsilon_min:     float = 0.01
    ) -> None:
        self.discount_factor = discount_factor
        self.batch_size      = batch_size
        self.epsilon         = epsilon
        self.epsilon_decay   = epsilon_decay
        self.epsilon_min     = epsilon_min

        self.actions   = [0, 1]
        self.nactions  = 2

        self.memory = []

        self.qnet      = QNet()
        self.targetnet = QNet()
        self.opt       = tg.nn.optim.Adam(tg.nn.state.get_parameters(self.qnet))
        self.update_target_net()

    def get_action(self, state: np.ndarray) -> np.ndarray:
        if state.ndim == 1:
            state = np.expand_dims(state, axis=0)
        bs = state.shape[0]
        if np.random.uniform() < self.epsilon:
            return np.random.choice(self.actions, size=bs)
        state  = tg.Tensor(state)
        action = self.qnet(state).argmax(axis=1).numpy()
        return action

    def update_target_net(self) -> None:
        qnet_state   = tg.nn.state.get_state_dict(self.qnet)
        target_state = tg.nn.state.get_state_dict(self.targetnet)
        for name, target_tensor in target_state.items():
            target_tensor.realize().assign(qnet_state[name].detach()).realize()

    def append_memory(self, state, action, reward, new_state, done) -> None:
        self.memory.append((state, action, reward, new_state, done))

    def train(self) -> None:
        batch = random.sample(self.memory, self.batch_size)
        batch = np.asarray(batch, dtype=object)

        states      = tg.Tensor(np.stack(batch[:, 0]).astype(np.float32))
        actions     = tg.Tensor(batch[:, 1].astype(np.int32))
        rewards     = tg.Tensor(batch[:, 2].astype(np.float32))
        next_states = tg.Tensor(np.stack(batch[:, 3]).astype(np.float32))
        dones       = batch[:, 4].astype(np.bool)
        not_dones   = tg.Tensor((~dones).astype(np.float32))
        
        q_pred = self.qnet(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        next_actions  = self.qnet(next_states).argmax(axis=1).unsqueeze(1)
        next_q_target = self.targetnet(next_states).gather(1, next_actions).squeeze(1)
        next_q_target = next_q_target * not_dones
        q_target      = rewards + self.discount_factor * next_q_target
        q_target      = q_target.detach()

        self.opt.zero_grad()
        loss = (q_pred - q_target).square().mean()
        loss.backward()
        self.opt.step()

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        else: self.epsilon = self.epsilon_min

def test(game, agent: Agent) -> None:
    ...

def run(game, agent: Agent, epochs: int = 100, steps_per_epoch: int = 2000) -> None:
    ...

if __name__ == "__main__":
    env = gym.make("CartPole-v1")
    agent = Agent()

