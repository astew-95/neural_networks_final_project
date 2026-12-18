"""
The original periodic Ising log reward.

This function implements the standard nearest-neighbor Ising energy as a log Boltzmann reward.
Note b_i=h_i/(k_BT) and K=J/(k_BT).

Paper reference: 
See Onsager (1944) for the classical 2D zero-field model and
Zhang et al. (2022) for energy-based GFlowNets applied to Ising systems.

"""

def log_reward(spins, fields, couplings, model_type="ising"):
    """
    Spin Reward function

    Ising: 
        NxN Ising grid with periodic boundaries in both directions.
    
    """
    if model_type=="ising":
        try:
            grid = spins.reshape(spins.shape[0], int(spins.shape[-1] ** 0.5), int(spins.shape[-1] ** 0.5))
        except:
            raise SyntaxError(f"Incorrect Ising Shape. Unable to reshape spins of shape {spins.shape} into an NxN grid")
        neighbor_products = grid * ( grid.roll(-1, dims=-1) + grid.roll(-1, dims=-2)) # counts neighbors across rolling edges 
        
        field_reward = (fields * spins).sum(-1)
        interaction_reward = couplings * neighbor_products.sum(dim=(-2, -1))
        
        # return energy which is a sum of field and energy neighbor interactions. Note that direct energy is the log of the reward function, see Boltzmann Distribution for reference as to why. 
        return field_reward + interaction_reward
    else:
        raise NotImplementedError("Ising Model is the only reward type implemented. Unknown reward type.")
