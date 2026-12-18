# About Tasks


I wanted to make the code as versatile as possible, perhaps generalizing to other tasks like molecule generation. 

The Base Class for the GFlowNet Task is very simple, and can be extended to other tasks using the Protocol feature in python. 

Currently, Ising is the only task that has been implemented, however this base class allows for 
versatile task definitions for the GFlowNet in the future, including potentially molecule generation. 


You would also need to define molecule_reward.py in rewards/, analagous to rewards/spin_reward.py for example:

"""rewards/molecule_reward.py"""

def log_reward(molecules, condition=None):
    # TOD0 : define log reward for molecule generation. 

