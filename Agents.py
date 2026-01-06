import random
import numpy as np
import math
from collections import deque, defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from BlackJackENV import BJENV

class RandomAgent:
    def chooseAction(self,state):
        return random.choice([0,1])

class QLearningAgent:
    """ Simple Q-Learning Agent for BlackJack """
    def __init__(self,alpha=0.2,gamma=0.9,epsilon=0.2, exploration: str = "epsilon", tau: float = 1.0): # tau for boltzmann
        self.qtable = {} #(state,action) -> value
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.exploration = exploration
        self.tau = max(tau, 1e-6)
        # UCB bookkeeping: visit counts per state and per (state, action)
        self.state_counts = defaultdict(int)
        self.action_counts = defaultdict(int)

    def chooseAction(self,state):
        state_key = tuple(state) if isinstance(state, list) else state
        q_values = np.array([
            self.qtable.get((state_key, 0), 0.0),
            self.qtable.get((state_key, 1), 0.0)
        ], dtype=float)

        if self.exploration == "boltzmann":
            # Boltzmann/softmax exploration over Q-values
            # pi(a|s) ∝ exp(Q(s,a)/tau)
            z = (q_values - q_values.max())/self.tau
            probs = np.exp(z)
            probs = probs / probs.sum() if probs.sum() > 0 else np.array([0.5,0.5])
            return np.random.choice([0,1], p=probs)
        elif self.exploration == "UCB":
            # Upper Confidence Bound (UCB) exploration using visit counts
            # Increment state visit count
            self.state_counts[state_key] += 1
            total_counts = max(1, self.state_counts[state_key])
            c = 1.0  # exploration coefficient
            ucb_values = []
            for a in [0, 1]:
                q_value = float(self.qtable.get((state_key, a), 0.0))
                n_sa = self.action_counts[(state_key, a)]
                bonus = c * math.sqrt(max(0.0, math.log(total_counts)) / max(1, n_sa + 1))
                ucb_values.append(q_value + bonus)
            action = int(np.argmax(ucb_values))
            # Increment chosen (state, action) count
            self.action_counts[(state_key, action)] += 1
            return action
        else:
            # epsilon-greedy (default)
            if random.random() < self.epsilon:
                return random.choice([0,1])
            return int(np.argmax(q_values))
        
        
    def update(self,state,action,reward,nextState,done):
        # Convert states to tuples for use as dictionary keys
        state_key = tuple(state) if isinstance(state, list) else state
        next_state_key = tuple(nextState) if isinstance(nextState, list) else nextState
        
        current = self.qtable.get((state_key, action), 0)

        if done:
            target = reward
        else:
            # Get max Q-value for next state across both actions
            next_q_values = [self.qtable.get((next_state_key, 0), 0), self.qtable.get((next_state_key, 1), 0)]
            target = reward + self.gamma * max(next_q_values)

        # Initialize the Q-table entry if it doesn't exist
        if (state_key, action) not in self.qtable:
            self.qtable[(state_key, action)] = 0
            # Initialize action count as well to avoid zero-division in UCB
            _ = self.action_counts[(state_key, action)]
            
        self.qtable[(state_key, action)] += self.alpha * (target - current)

class QLearningAgentReplay:
    """ Q-Learning Agent with Experience Replay for BlackJack """
    def __init__(self,alpha=0.1,gamma=0.9,epsilon=0.2,buffer_size=1000,batch_size=32): # batch_size for replay
        self.qtable = {} #(state,action) -> value
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.replay_buffer = deque(maxlen=buffer_size)
        self.batch_size = batch_size

    def chooseAction(self,state):
        if random.random() < self.epsilon:
            return random.choice([0,1]) #explore
        else:
            state_key = tuple(state) if isinstance(state, list) else state
            q_values = [self.qtable.get((state_key, 0), 0), self.qtable.get((state_key, 1), 0)]
            return np.argmax(q_values) # exploit
        
    def storeTransition(self,state,action,reward,nextState,done):
        self.replay_buffer.append((state,action,reward,nextState,done))
    
    def learn(self):
        if len(self.replay_buffer) < self.batch_size:
            return
        
        batch = random.sample(self.replay_buffer, self.batch_size)
        
        for state, action, reward, nextState, done in batch:
            self.update(state, action, reward, nextState, done)
    
    def update(self,state,action,reward,nextState,done):
        state_key = tuple(state) if isinstance(state, list) else state
        next_state_key = tuple(nextState) if isinstance(nextState, list) else nextState
        
        current = self.qtable.get((state_key, action), 0)

        if done:
            target = reward
        else:
            next_q_values = [self.qtable.get((next_state_key, 0), 0), self.qtable.get((next_state_key, 1), 0)]
            target = reward + self.gamma * max(next_q_values)

        if (state_key, action) not in self.qtable:
            self.qtable[(state_key, action)] = 0
            
        self.qtable[(state_key, action)] += self.alpha * (target - current)


class ReplayBuffer:
    """ Experience Replay Buffer """
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        state, action, reward, next_state, done = zip(*random.sample(self.buffer, batch_size))
        return np.array(state), action, reward, np.array(next_state), done

    def __len__(self):
        return len(self.buffer)

class DQN(nn.Module):
    def __init__(self, input_dim=2, hidden=64, output_dim=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, output_dim)
        )

    def forward(self, x):
        return self.net(x)

class DeepQNetworkAgent:
    """ Deep Q-Network Agent for BlackJack"""

    def __init__(self, alpha=0.001, gamma=0.9, epsilon=0.2, exploration: str = "epsilon", tau: float = 1.0):
        self.device = torch.device("cpu")
        self.q_net = DQN().to(self.device)
        self.target_net = DQN().to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=alpha)
        self.replay = ReplayBuffer(10000)
        self.gamma = gamma

        self.epsilon = epsilon
        self.epsilon_decay = 0.9999
        self.epsilon_start = 1.0
        self.epsilon_final = 0.05
        self.frame_idx = 0

        self.batch_size = 64
        self.target_update = 1000
        self.exploration = exploration
        self.tau = max(tau, 1e-6)
        # UCB bookkeeping: visit counts per state and per (state, action)
        self.state_counts = defaultdict(int)
        self.action_counts = defaultdict(int)

    def epsilon_by_frame(self):
        return self.epsilon_final + (self.epsilon_start - self.epsilon_final) * math.exp(-self.epsilon_decay * self.frame_idx)
    
    def chooseAction(self, state):
        return self.select_action(state)
    
    def select_action(self, state):
        eps = self.epsilon_by_frame()
        self.frame_idx += 1
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.q_net(state_t).squeeze(0)

        if self.exploration == "boltzmann":
            z = (q_values - q_values.max())/self.tau
            probs = torch.softmax(z, dim=-1)
            action = torch.multinomial(probs, num_samples=1).item()
            return action
        if self.exploration == "UCB":
            # Upper Confidence Bound (UCB) exploration using visit counts and NN Q estimates
            state_key = tuple(state) if isinstance(state, list) else state
            self.state_counts[state_key] += 1
            total_counts = max(1, self.state_counts[state_key])
            c = 1.0
            ucb_values = []
            for a in [0, 1]:
                q_val = float(q_values[a].item())
                n_sa = self.action_counts[(state_key, a)]
                bonus = c * math.sqrt(max(0.0, math.log(total_counts)) / max(1, n_sa + 1))
                ucb_values.append(q_val + bonus)
            action = int(np.argmax(ucb_values))
            self.action_counts[(state_key, action)] += 1
            return action
        else:
            if random.random() < eps:
                return random.choice([0, 1])  # Explore
            return q_values.argmax().item()  # Exploit
    
    def storeTransition(self, state, action, reward, next_state, done):
        self.replay.push(state, action, reward, next_state, done)
    
    def learn(self):
        loss = self.update()
        self.maybe_update_target()
        return loss
    
    def update(self):
        if len(self.replay) < self.batch_size:
            return None
        
        state, action, reward, next_state, done = self.replay.sample(self.batch_size)
        state = torch.FloatTensor(state).to(self.device)
        next_state = torch.FloatTensor(next_state).to(self.device)
        action = torch.LongTensor(action).to(self.device)
        reward = torch.FloatTensor(reward).to(self.device)
        done = torch.FloatTensor(done).to(self.device)

        q_values = self.q_net(state).gather(1, action.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q_values = self.target_net(next_state).max(1)[0]
            target_q_values = reward + self.gamma * next_q_values * (1 - done)
        
        loss = F.mse_loss(q_values, target_q_values)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()
    
    def maybe_update_target(self):
        if self.frame_idx % self.target_update == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())


def describe():
    print("-Agents Module: Contains various agent implementations for BlackJack including RandomAgent, QLearningAgent, QLearningAgentReplay, and DeepQNetworkAgent.")
    print("-Each agent has methods to choose actions and update their knowledge based on game experiences.")
    print("-DeepQNetworkAgent utilizes a neural network for approximating Q-values and supports different exploration strategies.")
    print("-QLearningAgentReplay incorporates experience replay to enhance learning stability.")
    print("-QLearningAgent implements standard Q-learning with options for epsilon-greedy, Boltzmann, and UCB exploration.")


if __name__ == "__main__":
    describe()
    