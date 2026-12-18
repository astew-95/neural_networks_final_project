"""

A Base Class for the GFlowNet Task. 

I wanted to make the code as versatile as possible, perhaps generalizing to other tasks like molecule generation.

Currently, Ising is the only task that has been implemented, however this base class allows for 
versatile task definitions for the GFlowNet in the future, including potentially molecule generation. 

"""
from typing import Protocol # Any class with a compatible initial_state, etc can satisfy the protocol.

class AssignmentTask(Protocol):
    def initial_state(self, batch_size, device): ...
    def assign(self, spins, known_mask, site, values): ...
    def is_terminal(self, known_mask): ...
