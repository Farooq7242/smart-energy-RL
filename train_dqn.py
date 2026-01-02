from env.building_env import SmartBuildingEnv
from agent.dqn_agent import DQNAgent
import torch

EPISODES = 300

env = SmartBuildingEnv()
agent = DQNAgent(state_size=4, action_size=3)

for episode in range(EPISODES):
    state = env.reset()
    total_reward = 0
    done = False

    while not done:
        action = agent.act(state)
        next_state, reward, done = env.step(action)

        agent.memory.push(state, action, reward, next_state, done)
        agent.learn()

        state = next_state
        total_reward += reward

    agent.update_target()
    print(f"Episode {episode}, Reward: {round(total_reward, 2)}")

torch.save(agent.policy_net.state_dict(), "dqn_model.pth")
print("Training complete & model saved")
