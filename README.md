Autonomous Driving using Reinforcement Learning

This project implements an autonomous driving agent using Reinforcement Learning (PPO) in the CarRacing-v3 environment from Gymnasium.

 Overview

The agent learns to drive a car by interacting with the environment and maximizing rewards using the Proximal Policy Optimization (PPO) algorithm.

The model uses a CNN-based policy (CnnPolicy) to process image inputs and output continuous driving actions.

Key Concepts

Reinforcement Learning (RL)
Actor-Critic Architecture
Proximal Policy Optimization (PPO)
Convolutional Neural Networks (CNN)

Technologies Used

Python
Stable-Baselines3
Gymnasium (CarRacing-v3)
PyTorch
TensorBoard
Matplotlib
Project Structure
SelfDrivingRL/
│
├── train.py        # Training script
├── test.py         # Run trained model
├── evaluate.py     # Evaluate performance
├── plot_rewards.py # Plot reward graph
├── check_env.py    # Environment test
│
├── models/         # Saved models
├── logs/           # Training logs
How It Works
The environment provides image observations
CNN extracts features from images
PPO policy outputs actions (steering, acceleration, brake)
Rewards guide learning
Actor-Critic updates improve policy
Results
Initial reward: ~ -50 (random behavior)
Final reward: Improved significantly (learned driving behavior)
Demonstrates gradual learning through reward optimization
How to Run
1. Install dependencies
pip install torch torchvision
pip install gymnasium[box2d]
pip install stable-baselines3[extra]
pip install matplotlib pandas tensorboard opencv-python
2. Train model
python train.py
3. Run trained model
python test.py
4. View graphs
tensorboard --logdir=logs


 Evaluation

The model is evaluated using:

Mean episode reward
TensorBoard training curves
Reward progression over time
onclusion

This project demonstrates how reinforcement learning can be used for autonomous driving using image-based inputs and continuous control.

Future Improvements
GPU acceleration
Hyperparameter tuning
Better reward shaping
Advanced architectures
