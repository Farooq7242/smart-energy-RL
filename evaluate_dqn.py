from env.building_env import SmartBuildingEnv
from agent.dqn_agent import DQNAgent
import torch

env = SmartBuildingEnv()
agent = DQNAgent(4, 3)

agent.policy_net.load_state_dict(torch.load("dqn_model.pth", map_location="cpu"))
agent.policy_net.eval()

state = env.reset()
done = False

while not done:
    action = agent.act(state, explore=False)
    next_state, reward, done = env.step(action)

    print(
        f"Temp: {next_state[0]*50:.2f}°C | "
        f"Hour: {int(next_state[1]*23)} | "
        f"Action: {action} | Reward: {round(reward,2)}"
    )
    state = next_state
