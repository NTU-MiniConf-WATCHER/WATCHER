from stable_baselines3 import HerReplayBuffer, DDPG
import gymnasium as gym
import gymnasium_robotics

def main():
    gym.register_envs(gymnasium_robotics)
    env = gym.make('FetchReach-v4')
    model = DDPG(
        "MultiInputPolicy",
        env,
        learning_rate=1e-4,
        tau=1e-3,
        replay_buffer_class=HerReplayBuffer,
        replay_buffer_kwargs=dict(
            n_sampled_goal=1,
            goal_selection_strategy='final',
        ),
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], qf=[256, 256])),
        verbose=1,
        tensorboard_log='./runs'
    )
    model.learn(2 * 10**5)
    model.save('baseline')

if __name__ == '__main__':
    main()

