import argparse
import random
from collections import deque
from time import perf_counter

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
        discount_factor: float = 0.99, 
        batch_size:      int   = 128,
        epsilon:         float = 0.1,
        epsilon_decay:   float = 0.999,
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

    def append_memory(self, state, action, reward, next_state, done) -> None:
        self.memory.append((state, action, reward, next_state, done))

    def clear_memory(self) -> None:
        self.memory.clear()

    def train(self) -> float:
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

        return float(loss.item())

def test(env, agent: Agent) -> float:
    epsilon        = agent.epsilon
    episode_return = 0.0
    agent.epsilon  = 0.0
    try:
        with tg.Context(TRAINING=0):
            state, info = env.reset()
            done        = False
            while not done:
                action = agent.get_action(state).item()
                state, reward, terminated, truncated, info = env.step(action)
                episode_return += reward
                done = terminated or truncated
    finally:
        agent.epsilon = epsilon

    return float(episode_return)

def run(
    env, agent: Agent, epochs: int = 100, steps_per_epoch: int = 1000,
    train_every: int  = 50,
    plot:        bool = False,
    test_every:  int  = 10,
) -> dict[str, list[int | float]]:
    if train_every < 1:
        raise ValueError("train_every must be positive")
    if test_every < 0:
        raise ValueError("test_every must be non-negative")
    history        = {name: [] for name in (
        "total_steps", "total_updates", "total_episodes", "mean_return", "std_return",
        "mean_return_20", "mean_loss", "epsilon", "epoch_seconds", "test_return",
    )}
    recent_returns = deque(maxlen=20)
    episode_return = 0.0
    total_steps    = 0
    total_updates  = 0
    total_episodes = 0
    if plot:
        import matplotlib.pyplot as plt

        figure, axes = plt.subplots(layout="constrained")
        return_line  = axes.plot([], [], marker="o", markersize=3)[0]
        axes.set(
            title  = "CartPole learning progress",
            xlabel = "Epoch",
            ylabel = "Mean return (last 20 episodes)",
            xlim   = (0.5, max(epochs, 1) + 0.5),
            ylim   = (0, 500),
        )
        axes.grid(alpha=0.3)
        plt.show(block=False)
        plt.pause(0.001)

    state, info    = env.reset()
    epoch_progress = tqdm.trange(epochs, colour="blue", leave=True, position=0)
    for epoch in epoch_progress:
        epoch_start   = perf_counter()
        epoch_returns = []
        epoch_losses  = []
        for _ in tqdm.trange(steps_per_epoch, colour="green", leave=False):
            action = agent.get_action(state).item()
            next_state, reward, terminated, truncated, info = env.step(action)
            episode_return += reward

            done = terminated or truncated
            agent.append_memory(state, action, reward, next_state, terminated)
            total_steps += 1

            if len(agent.memory) >= agent.batch_size and total_steps % train_every == 0:
                with tg.Context(TRAINING=1):
                    epoch_losses.append(agent.train())
                total_updates += 1
            
            if done:
                epoch_returns.append(episode_return)
                recent_returns.append(episode_return)
                total_episodes += 1
                episode_return = 0.0
                state, info    = env.reset()
            else: state = next_state
        agent.update_target_net()

        epoch_metrics = {
            "total_steps": total_steps,
            "total_updates": total_updates,
            "total_episodes": total_episodes,
            "mean_return": float(np.mean(epoch_returns)) if epoch_returns else float("nan"),
            "std_return": float(np.std(epoch_returns)) if epoch_returns else float("nan"),
            "mean_return_20": float(np.mean(recent_returns)) if recent_returns else float("nan"),
            "mean_loss": float(np.mean(epoch_losses)) if epoch_losses else float("nan"),
            "epsilon": agent.epsilon,
            "epoch_seconds": perf_counter() - epoch_start,
            "test_return": float("nan"),
        }
        for name, value in epoch_metrics.items():
            history[name].append(value)
        epoch_progress.set_postfix(
            return_20 = f"{epoch_metrics['mean_return_20']:.1f}",
            loss      = f"{epoch_metrics['mean_loss']:.4f}",
            epsilon   = f"{agent.epsilon:.3f}",
        )
        if plot and plt.fignum_exists(figure.number):
            return_line.set_data(range(1, epoch + 2), history["mean_return_20"])
            figure.canvas.draw_idle()
            plt.pause(0.001)
        if test_every and (epoch + 1) % test_every == 0:
            test_env = gym.make("CartPole-v1", render_mode="human")
            try:
                test_return = test(test_env, agent)
            finally:
                test_env.close()
            history["test_return"][-1] = test_return
            tqdm.tqdm.write(f"Epoch {epoch + 1}: test return = {test_return:.1f}")

    return history



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a tinygrad DQN on CartPole.")
    parser.add_argument("--plot", action="store_true", help="Plot episode return after each epoch.")
    args  = parser.parse_args()
    env   = gym.make("CartPole-v1")
    agent = Agent()
    try:
        history = run(env, agent, train_every=20, plot=args.plot)
    finally:
        env.close()

    if args.plot:
        import matplotlib.pyplot as plt

        plt.show(block=True)
