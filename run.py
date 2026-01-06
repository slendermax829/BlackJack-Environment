import argparse
import time
import os
from Agents import QLearningAgent, QLearningAgentReplay, RandomAgent, DeepQNetworkAgent
from BlackJackENV import BJENV

import numpy as np
import matplotlib.pyplot as plt

arg_parser = argparse.ArgumentParser(prog="BlackJackAI", description="Black Jack AI Environment")

description_group = arg_parser.add_argument_group('Description')
description_group.add_argument('-desc','-d',type=str,help='Show description of the BlackJack environment and agents')

training_group = arg_parser.add_argument_group('Training Options')
training_group.add_argument('-agent','-a',type=str,default='QLearning',help='Type of agent to use: QLearning, QLearningReplay, DeepQNetwork')
training_group.add_argument('-episodes','-e',type=int,default=50000,help='Number of training episodes')
training_group.add_argument('-exploration','-ex',type=str,choices=['epsilon','boltzmann','UCB'],default='epsilon',help='Exploration strategy for learning agents')

graph_group = arg_parser.add_argument_group('Graph Options')
graph_group.add_argument('-graph','-g',action='store_true',help='Show training graph')

def trainAgent(agent='QLearning', episodes=50000, showGraph=False, exploration='epsilon', tau=1.0):
   try:
      startime = time.time()
      if agent == 'QLearning':
        agent = QLearningAgent(exploration=exploration, tau=tau)
      #elif agent == 'Random':
         #agent = RandomAgent()
      else:
        raise ValueError("Invalid agent type. Choose 'Random' or 'QLearning'.")
            
      env = BJENV()
      rewards = []
      print("Rewards: +1 for win, 0 for draw, -1 for lose/bust")

      for episode in range(episodes):
        state = env.reset()
        done = False
        totalReward = 0

        while not done:
            action = agent.chooseAction(state)
            nextState, reward, done = env.step(action) # Take action in the environment
            agent.update(state, action, reward, nextState, done) # Update Q-values
            state = nextState
            totalReward += reward
        
        rewards.append(totalReward)

        if(episode + 1) % 10000 == 0:
            elapsed_time = time.time() - startime
            print(f"Episode {episode + 1}, Average Reward: {sum(rewards[-100:]) / 100}, Time Elapsed: {elapsed_time:.2f}s")

      print("Overall Average Reward:", sum(rewards) / len(rewards),"\n\n")
      if(showGraph == True):
        _plotResults(rewards)
      return rewards, agent
    
   except Exception as e:
     print("An error occurred during training:", str(e))

def trainQLAReplayAgent(episodes=50000, showGraph=False):
   try:
      start_time = time.time()
      agent = QLearningAgentReplay()

      env = BJENV()
      rewards = []

      for episode in range(episodes):
        state = env.reset()
        done = False
        totalReward = 0

        while not done:
            action = agent.chooseAction(state)
            nextState, reward, done = env.step(action) # Take action in the environment
            agent.update(state, action, reward, nextState, done) # Update Q-values
            state = nextState
            totalReward += reward
        
        rewards.append(totalReward)

        if(episode + 1) % 10000 == 0:
            elapsed_time = time.time() - start_time
            print(f"Episode {episode + 1}, Average Reward: {sum(rewards[-100:]) / 100}, Time Elapsed: {elapsed_time:.2f}s")

      print("Overall Average Reward:", sum(rewards) / len(rewards),"\n\n")
      if(showGraph == True):
        _plotResults(rewards)
      return rewards, agent
   
   except Exception as e:
      print("An error occurred during Q-Learning with Replay training:", str(e))

def trainDQNAgent(episodes=50000, showGraph=False, exploration='epsilon', tau=1.0):
  try:
    # Pass exploration flags to DQN
    agent = DeepQNetworkAgent(exploration=exploration, tau=tau)

    env = BJENV()
    rewards = []
    losses = []
    start_time = time.time()

    for episode in range(1, episodes + 1):
      state = env.reset()
      done = False
      totalReward = 0.0
      steps = 0

      while not done:
        action = agent.chooseAction(state)
        nextState, reward, done = env.step(action) # Take action in the environment
        agent.storeTransition(state, action, reward, nextState, done)
        loss = agent.learn()
        state = nextState
        totalReward += reward
            
        if loss is not None:
          losses.append(loss)

      rewards.append(totalReward)

      if episode % 1000 == 0:
        elapsed_time = time.time() - start_time
        print(f"Episode {episode}, Average Reward: {sum(rewards[-1000:]) / 1000}, Time Elapsed: {elapsed_time:.2f}s")
            
    print("Overall Average Reward:", sum(rewards) / len(rewards),"\n\n")
    if(showGraph == True):
      _plotResults(rewards)
    return rewards, agent
   
  except Exception as e:
    print("An error occurred during DQN training:", str(e))


def _plotResults(rewards):


    avg_rewards = [np.mean(rewards[i:i+1000]) for i in range(0, len(rewards), 1000)]

    fig = plt.figure()
    fig.canvas.manager.set_window_title(f"Training Results: Total Episodes: {len(rewards)}, Agent: {args.agent}")
    plt.plot(avg_rewards)
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.title('Training Progress')
    plt.suptitle("Episodes: " + str(len(rewards)), fontsize=10)
    plt.figtext(0.99, 0.01, f'Agent: {args.agent}, Exploration: {args.exploration}', horizontalalignment='right', fontsize=8)

    print("Would you like to save the training results graph? (y/n): ", end="")

    while True:
        ans = input().strip().lower()
        if ans is not None and ans in ['y', 'n']:
            break
        else:
            print("Invalid input. Please enter 'y' or 'n'.")
            
    if ans == 'y':
        print("Saving graph...\n")

        try:
            if os.path.exists("results") and os.path.isfile("results"):
                plt.savefig(f"results/Training_{args.agent}_Exp_{args.exploration}_Eps{len(rewards)}.png")
            else:
                os.makedirs("results", exist_ok=True)
                plt.savefig(f"results/Training_{args.agent}_Exp_{args.exploration}_Eps{len(rewards)}.png")
            print("Graph saved successfully.\n")
        except:
            print("Error saving graph.\n")

    print("Would you like to display the training results graph? (y/n): ", end="")

    while True:
        ans = input().strip().lower()
        if ans is not None and ans in ['y', 'n']:
            break
        else:
            print("Invalid input. Please enter 'y' or 'n'.")
            
    if ans == 'y':
     plt.show()
    else:
       plt.close()


if __name__ == "__main__":

    args = arg_parser.parse_args()

    if args.desc:
       try:
          if args.desc.lower() == 'env':
             from BlackJackENV import describe
             describe()
          if args.desc.lower() == 'deck':
             from BlackJack import describe
             describe()
          if args.desc.lower() == 'agents':
             from Agents import describe
             describe()
          else:
             print("Please enter 'env', 'deck', or 'agents' to see the respective description.")

       except:
          print("Error displaying description. Please ensure you entered 'env', 'deck', or 'agents' correctly.")
       exit(0) # Exit after showing description

    #args = arg_parser.parse_args()

    try:
        if args.agent not in ['QLearning', 'QLearningReplay', 'DeepQNetwork']:
            raise ValueError("Invalid agent type. Choose 'QLearning', 'QLearningReplay', or 'DeepQNetwork'")
        
        if args.episodes <= 0:
            raise ValueError("Number of episodes must be a positive integer.")
        
        if args.graph not in [True, False]:
            raise ValueError("Graph argument must be a boolean value.")
        
        if args.exploration not in ['epsilon', 'boltzmann', 'UCB']:
            raise ValueError("Invalid exploration strategy. Choose 'epsilon', 'boltzmann', or 'UCB'.")

        if args.agent == 'DeepQNetwork':
            trainDQNAgent(episodes= args.episodes, showGraph=args.graph, exploration=args.exploration, tau=1.0)
            print("\nTraining completed.")

        elif args.agent == 'QLearningReplay':
            trainQLAReplayAgent(episodes= args.episodes, showGraph=args.graph)
            print("\nTraining completed.")
        else:
            trainAgent(agent = args.agent,episodes= args.episodes, showGraph=args.graph, exploration=args.exploration, tau=1.0)
            print("Training completed.")

    except ValueError as ve:
       print(str(ve))