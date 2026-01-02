# Smart Energy RL

This repository implements a simple Deep Q-Network (DQN) agent for learning energy management policies in a simulated building environment.

**Key features**
- Trainable DQN agent with replay buffer and target network.
- Simple building environment simulating temperature, time and actions.
- Scripts for training and evaluating the agent.

**Repository structure**
- `config.py`: project configuration (if present).
- `train_dqn.py`: training loop that saves the trained model as `dqn_model.pth`.
- `evaluate_dqn.py`: loads `dqn_model.pth` and runs a single evaluation episode.
- `requirements.txt`: Python dependencies.
- `agent/`: agent implementation
	- `dqn_agent.py`: `DQN` network and `DQNAgent` implementation.
	- `replay_buffer.py`: experience replay buffer.
- `env/`: environment implementation
	- `building_env.py`, `smart_env.py`: environment and wrappers.

**Setup**
1. Create and activate a virtual environment (Windows example):

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

**Training**
Run the training script to train the DQN agent and save the model:

```bash
python train_dqn.py
```

The trained policy network is saved as `dqn_model.pth` in the project root.

**Evaluation**
After training (or if you already have `dqn_model.pth`), run:

```bash
python evaluate_dqn.py
```

This will load the saved policy network and run one evaluation episode printing state and actions.

**Notes & Tips**
- GPU: If a CUDA device is available, the agent will use it automatically.
- Hyperparameters: Tune learning rate, batch size, and epsilon schedule in `agent/dqn_agent.py` or add a `config.py` to centralize settings.
- Saving/Loading: The training script saves `agent.policy_net` weights. If you change the network name, update the save/load calls in `train_dqn.py` and `evaluate_dqn.py`.

**Contact / Help**
If you need help adapting the project or adding features (training loops, logging, multiple episodes evaluation), tell me what you'd like to change.
