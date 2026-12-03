import random

import gymnasium as gym
import numpy as np
import tinygrad as tg
import tqdm


class QNet:
    def __init__(self) -> None:
        self.fc1 = tg.nn.Linear(5, 32)
        self.fc2 = tg.nn.Linear(32, 1)

    def __call__(self, x: tg.Tensor) -> tg.Tensor:
        x = self.fc1(x)
        x = x.leaky_relu()
        x = self.fc2(x)
        return x

class Agent:
    def __init__(
        self, 
        actions:         np.ndarray,
        discount_factor: float = 0.9, 
        batch_size:      int = 16,
        epsilon:         float = 0.1,
        epsilon_decay:   float = 0.9996,
        epsilon_min:     float = 0.01
    ) -> None:
        self.discount_factor = discount_factor
        self.batch_size      = batch_size
        self.epsilon         = epsilon
        self.epsilon_decay   = epsilon_decay
        self.epsilon_min     = epsilon_min

        self.action   = actions
        self.nactions = len(actions)
        self.memory   = []

        self.qnet      = QNet()
        self.targetnet = QNet()
        self.opt       = tg.nn.optim.Adam(tg.nn.state.get_parameters(self.qnet))

    def get_action(self, state: np.ndarray) -> np.ndarray:
        bs = state.shape[0]
        if np.random.uniform() < self.epsilon:
            indices = np.random.choice(self.nactions, size=bs)
            return self.actions[indices]
        state  = tg.Tensor(state)
        action = self.qnet(state).argmax(axis=1)
        return action

    def update_target_net(self) -> None:
        qnet_state   = tg.nn.state.get_state_dict(self.qnet)
        target_state = tg.nn.state.get_state_dict(self.targetnet)
        for name, target_tensor in target_state.items():
            target_tensor.realize().assign(qnet_state[name].detach()).realize()

    def append_memory(self, state, action, reward, new_state, done) -> None:
        self.memory.append((state, action, reward, new_state, done))

    def train(self) -> None:
        batch = np.random.choice(self.memory, self.batch_size, replace=False)
        batch = np.asarray(batch, dtype=object)

        states     = np.stack(batch[:, 0]).astype(np.float32)
        actions    = batch[:, 1].astype(np.int32)
        rewards    = batch[:, 2].astype(np.float32)
        new_states = np.stack(batch[:, 3]).astype(np.float32)
        dones      = batch[:, 4].astype(np.bool)
        not_dones  = ~dones
        
        qnet_input = np.hstack(
            (states, np.expand_dims(actions, axis=1))
        )
        qnet_input = tg.Tensor(qnet_input)
        q_pred     = self.qnet(qnet_input)

        # TODO(Saad): Compute q_target = r + gamma * Q(s', argmax(qnet(s', a')))
        # Need to first compute self.qnet(new_state x all_actions) then get argmax
        new_state_qvalues = []
        for action in self.actions:
            qnet_input = np.hstack(
                (new_states, action*np.ones((self.batch_size, 1)))
            )
            qnet_input = tg.Tensor(qnet_input)
            new_state_qvalues.append(self.qnet(qnet_input).numpy())
        new_state_qvalues = np.stack(new_state_qvalues)
        new_state_actions = np.argmax(new_state_qvalues, axis=0)
        new_state_actions = np.expand_dims(new_state_action, axis=1)
        targetnet_input   = np.hstack((new_states, new_state_actions))
        q_target = rewards + self.discount_factor * self.targetnet(targetnet_input)
        q_target = q_target.detach()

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

