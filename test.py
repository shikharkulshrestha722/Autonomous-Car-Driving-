import gymnasium as gym
from stable_baselines3 import PPO

model = PPO.load("models/ppo_car_final")

env = gym.make("CarRacing-v3", render_mode="human")

obs, _ = env.reset()

while True:
    action, _ = model.predict(obs)
    obs, reward, done, truncated, _ = env.step(action)

    if done or truncated:
        obs, _ = env.reset()

        #tensorboard --logdir=logs