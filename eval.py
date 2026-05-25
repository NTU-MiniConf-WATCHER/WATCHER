import sys
import torch
import gymnasium as gym
import gymnasium_robotics
from stable_baselines3 import DDPG
from tqdm import trange
from train import WATCHER

def main() -> None:
    weights = sys.argv[1]
    gym.register_envs(gymnasium_robotics)
    env = gym.make('FetchReach-v4')
    device = torch.device('cpu') # pyright: ignore
    if weights.endswith('.pt'):
        model = WATCHER(device, env, 50, lambda x: int(x == 0))
        model.load(weights)
    else:
        model = DDPG.load(weights, env)
    successes = 0
    for _ in trange(100):
        obs, info = env.reset()
        for _ in range(50):
            action, _ = model.predict(obs)
            obs, _, _, _, info = env.step(action)
        successes += info['is_success']
    print(f'Success rate: {successes}%')

if __name__ == '__main__':
    main()

