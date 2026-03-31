import gymnasium as gym
import os
import time
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback

os.makedirs("logs", exist_ok=True)
os.makedirs("models", exist_ok=True)

def make_env():
    return Monitor(
        gym.make("CarRacing-v3"),
        filename=f"./logs/monitor_{int(time.time())}.csv"
    )

env = DummyVecEnv([make_env])

checkpoint_callback = CheckpointCallback(
    save_freq=50000,
    save_path="./models/",
    name_prefix="ppo_car"
)

model = PPO(
    "CnnPolicy",
    env,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    verbose=1,
    tensorboard_log="./logs/",
    device="cpu"
)

model.learn(total_timesteps=200000, callback=checkpoint_callback)

model.save("models/ppo_car_final")

env.close()