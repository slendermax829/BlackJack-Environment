This is a testing ground for the Blackjack environment.

To run the program, on your shell/terminal, from the directory from the project type
python run.py

This will start a simple simulation of a Blackjack game.

the program also support command line arguments to customize the simulation.

when you type python run.py you can add the following arguments (flags):
-a --agent : specify the agent to use, options are QLearning, DeepQNetwork, QLearningReplay
-e --episodes : specify the number of episodes to run, default is 50000
-ex --exploration : specify the exploration strategy, options are epsilon, boltzmann, UCB
-g -graph : if this flag is set, the program will generate and save graphs of the results
-h --help : display help message with all options