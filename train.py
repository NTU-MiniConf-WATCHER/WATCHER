# pyright: reportPrivateImportUsage=false
import os
import random
import numpy as np
import gymnasium as gym
import gymnasium_robotics
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from tqdm import trange

class CircularBuffer:
    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.buffer = []
        self.tail = 0

    def add(self, item) -> None:
        if self.tail < len(self.buffer):
            self.buffer[self.tail] = item
        else:
            self.buffer.append(item)
        self.tail = (self.tail + 1) % self.capacity

    def sample(self, batch_size: int) -> list:
        return random.sample(self.buffer, batch_size)

class Actor(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, goal_dim: int,
                 hidden: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(state_dim + goal_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, action_dim)

    def forward(self, state: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        x = torch.cat([state, goal], 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.tanh(self.fc3(x))
        return x

class Timer(nn.Module):
    def __init__(self, goal_dim: int, hidden: int,
                 episode_length: int) -> None:
        super().__init__()
        self.episode_length = episode_length
        self.fc1 = nn.Linear(goal_dim * 2, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, 1)

    def forward(self, goal_a: torch.Tensor,
                goal_b: torch.Tensor) -> torch.Tensor:
        x = torch.cat([goal_a, goal_b], 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.softplus(self.fc3(x) + self.episode_length)
        return x

class Critic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, goal_dim: int,
                 hidden: int, episode_length: int) -> None:
        super().__init__()
        self.episode_length = episode_length
        self.fc1 = nn.Linear(state_dim + action_dim + goal_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, 1)

    def forward(self, state: torch.Tensor, action: torch.Tensor,
                goal: torch.Tensor) -> torch.Tensor:
        x = torch.cat([state, action, goal], 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.softplus(self.fc3(x) + self.episode_length)
        return x

class Duo:
    def __init__(self, device: torch.device,
                 network: type[nn.Module], *args) -> None:
        self.current = network(*args).to(device)
        self.target = network(*args).to(device)
        self.target.load_state_dict(self.current.state_dict())
        self.optimizer = torch.optim.Adam(self.current.parameters(), lr=1e-4)

    def optimize(self, loss: torch.Tensor) -> None:
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def update(self, tau: float) -> None:
        for x, y in zip(self.current.parameters(), self.target.parameters()):
            y.data.lerp_(x.data, tau)

class WATCHER:
    def __init__(self, device: torch.device, env: gym.Env,
                 episode_length: int, re2re) -> None:
        obs_space = env.observation_space
        state_shape = obs_space['observation'].shape # type: ignore
        goal_shape = obs_space['desired_goal'].shape # type: ignore
        state_dim = np.prod(np.array(state_shape))
        action_dim = np.prod(np.array(env.action_space.shape))
        goal_dim = np.prod(np.array(goal_shape))
        self.device = device
        self.env = env
        self.episode_length = episode_length
        self.re2re = re2re
        self.actor = Duo(device, Actor, state_dim, action_dim, goal_dim, 256)
        self.timer = Duo(device, Timer, goal_dim, 256, episode_length)
        self.critic = Duo(device, Critic, state_dim, action_dim, goal_dim,
                          256, episode_length)
        self.goals = CircularBuffer(10**6)
        self.replays = CircularBuffer(10**6)
        self.batch_size = 256
        self.noise = 0.2
        self.tau = 1e-3
        self.step = 0

    def ntft(self, x) -> torch.Tensor:
        return torch.tensor(np.array(x)).float().to(self.device)

    def act(self, obs: dict[str, np.ndarray], training: bool) -> np.ndarray:
        state = self.ntft(obs['observation']).unsqueeze(0)
        goal = self.ntft(obs['desired_goal']).unsqueeze(0)
        if training:
            waypoints = self.ntft(self.goals.sample(self.batch_size))
            achieved = self.ntft(obs['achieved_goal']).unsqueeze(0)
            distance = self.timer.current(achieved, goal).squeeze()
            s = achieved.repeat(self.batch_size, 1)
            g = goal.repeat(self.batch_size, 1)
            a = self.timer.current(s, waypoints)
            b = self.timer.current(waypoints, g)
            new_distances = (a + b).squeeze(1)
            relaxed = torch.min(new_distances)
            if relaxed < distance:
                goal = waypoints[torch.argmin(new_distances)].unsqueeze(0)
        actions = self.actor.current(state, goal)
        actions += training * self.noise * torch.randn_like(actions)
        return actions.squeeze(0).detach().cpu().numpy()

    def predict(self, obs: dict[str, np.ndarray]) -> tuple[np.ndarray, None]:
        return self.act(obs, False), None

    def update(self) -> tuple[float, float, float]:
        batch = self.replays.sample(self.batch_size)
        trans = tuple(map(self.ntft, zip(*batch)))
        states, actions, achieveds, next_achieveds, goals, reacheds = trans
        new_actions = self.actor.current(states, goals)

        values = self.timer.current(achieveds, goals)
        with torch.no_grad():
            value_targets = self.critic.current(states, new_actions, goals)
        value_loss = F.mse_loss(values, value_targets)
        self.timer.optimize(value_loss)

        q_values = self.critic.current(states, actions, goals)
        with torch.no_grad():
            distance = 1 + self.timer.target(next_achieveds, goals)
            q_targets = (1 - reacheds) * distance
        critic_loss = F.mse_loss(q_values, q_targets)
        self.critic.optimize(critic_loss)

        actor_loss = self.critic.current(states, new_actions, goals).mean()
        self.actor.optimize(actor_loss)

        self.timer.update(self.tau)
        return actor_loss.item(), critic_loss.item(), value_loss.item()

    def is_reached(self, achieved: np.ndarray, desired: np.ndarray) -> int:
        reward_func = self.env.unwrapped.compute_reward # type: ignore
        reward = reward_func(achieved, desired, {})
        return self.re2re(reward)

    def record(self, trajectory: list[tuple]) -> None:
        final = trajectory[-1][-1]['desired_goal']
        for obs, action, next_obs in trajectory:
            state = obs['observation']
            achieved = obs['achieved_goal']
            next_achieved = next_obs['achieved_goal']
            desired = obs['desired_goal']
            desired_reached = self.is_reached(achieved, desired)
            final_reached = self.is_reached(achieved, final)
            self.replays.add((state, action, achieved, next_achieved,
                              desired, [desired_reached]))
            self.replays.add((state, action, achieved, next_achieved,
                              final, [final_reached]))
            self.goals.add(achieved)

    def train(self, n_steps: int, check_freq: int) -> None:
        writer = SummaryWriter()
        prefix = writer.log_dir.split('/')[-1]
        os.makedirs(prefix, exist_ok=True)
        print(prefix)
        self.env.reset()
        for _ in range(self.batch_size):
            action = self.env.action_space.sample()
            goal = self.env.step(action)[0]['achieved_goal']
            self.goals.add(goal)
        obs, info = self.env.reset()
        trajectory, total, t = [], 0, 0
        returns = [-self.episode_length] * 100
        successes = [0] * 100
        for _ in trange(n_steps):
            if t >= self.episode_length:
                returns = returns[1:] + [total]
                successes = successes[1:] + [info['is_success']]
                ret = sum(returns) / 100
                succ = sum(successes) / 100
                writer.add_scalar('rollout/ep_rew_mean', ret, self.step)
                writer.add_scalar('rollout/success_rate', succ, self.step)
                self.record(trajectory)
                obs, info = self.env.reset()
                trajectory, total, t = [], 0, 0
            action = self.act(obs, True)
            next_obs, reward, _, _, info = self.env.step(action)
            total += float(reward)
            trajectory.append((obs, action, next_obs))
            obs = next_obs
            t += 1
            self.step += 1
            if self.step > 1000:
                actor_loss, critic_loss, value_loss = self.update()
                writer.add_scalar('train/actor_loss', actor_loss, self.step)
                writer.add_scalar('train/critic_loss', critic_loss, self.step)
                writer.add_scalar('train/value_loss', value_loss, self.step)
            if self.step % check_freq == 0:
                self.check(f'{prefix}/{self.step // check_freq}-check.pt')
                self.save(f'{prefix}/{self.step // check_freq}-actor.pt')

    def save(self, filename: str) -> None:
        torch.save(self.actor.current.state_dict(), filename)

    def load(self, filename: str) -> None:
        weights = torch.load(filename, self.device, weights_only=True)
        self.actor.current.load_state_dict(weights)

    def check(self, filename: str) -> None:
        torch.save({
            'actor': self.actor.current.state_dict(),
            'actor_optim': self.actor.optimizer.state_dict(),
            'critic': self.critic.current.state_dict(),
            'critic_optim': self.critic.optimizer.state_dict(),
            'timer': self.timer.current.state_dict(),
            'timer_target': self.timer.target.state_dict(),
            'timer_optim': self.timer.optimizer.state_dict(),
            'replays': self.replays.buffer,
            'replays_tail': self.replays.tail,
            'goals': self.goals.buffer,
            'goals_tail': self.goals.tail,
            'step': self.step
        }, filename)

    def resume(self, filename: str) -> int:
        checkpoint = torch.load(filename, self.device, weights_only=False)
        self.actor.current.load_state_dict(checkpoint['actor'])
        self.actor.optimizer.load_state_dict(checkpoint['actor_optim'])
        self.critic.current.load_state_dict(checkpoint['critic'])
        self.critic.optimizer.load_state_dict(checkpoint['critic_optim'])
        self.timer.current.load_state_dict(checkpoint['timer'])
        self.timer.target.load_state_dict(checkpoint['timer_target'])
        self.timer.optimizer.load_state_dict(checkpoint['timer_optim'])
        self.replays.buffer = checkpoint['replays']
        self.replays.tail = checkpoint['replays_tail']
        self.goals.buffer = checkpoint['goals']
        self.goals.tail = checkpoint['goals_tail']
        return checkpoint['step']

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gym.register_envs(gymnasium_robotics)
    env = gym.make('FetchReach-v4')
    episode_length = 50
    re2re = lambda x: int(x == 0)
    model = WATCHER(device, env, episode_length, re2re)
    model.train(2 * 10**5, 10**4)
    model.save('model.pt')

if __name__ == '__main__':
    main()

