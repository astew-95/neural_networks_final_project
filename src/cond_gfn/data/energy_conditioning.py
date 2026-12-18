"""

This file generates Ising fields (h) and couplings (J).

generate_fields_and_couplings: Generates spatially varying fields of sins and cosines using the random coefficients. 
"""
import math
import torch

def generate_fields_and_couplings(count, sites, generator):
    """
    Generates spatially varying fields of sins and cosines using the random coefficients. 

    Return fields [count, sites] and couplings [count]
    """
    coefficients = torch.rand(count, 5, generator=generator) * 2 - 1
    position = torch.arange(sites) * (2 * math.pi / sites)
    # Generate spatially varying fields of sins and cosines using the random coefficients. 
    fields = (0.35 * coefficients[:, :1]  + 0.45 * coefficients[:, 1:2] * position.sin()  + 0.45 * coefficients[:, 2:3] * position.cos()  + 0.20 * coefficients[:, 3:4] * (2 * position).sin())
    couplings = 0.1 + 0.5 * (coefficients[:, 4] + 1) / 2
    
    return {"fields": fields, "couplings": couplings} # Return fields [count, sites] and couplings [count]

def temperature_family(temperatures, sites, field, coupling):
    """
    Returns a fixed physical h and J, conditioned on temperatures. k_B = 1.
    """
    temperatures = torch.as_tensor(temperatures, dtype=torch.float32)
    fields = torch.full((len(temperatures), sites), float(field)) / temperatures[:, None]
    couplings = torch.full((len(temperatures),), float(coupling)) / temperatures
    return {"fields": fields, "couplings": couplings, "temperature": temperatures}

def generate_train_test_conditions(config):
    """
    This function creates conditions for training, validation, and testing given the data split.
    """
    phys = config["data"]["physical_conditions"]
    conditions = {}
    for split in ("train", "val", "test"):
        conditions[split] = {}
        for grid_size in config["task"][f"{split}_grid_sizes"]:
            num_sites = grid_size ** 2
            conditions[split][grid_size] = temperature_family([phys["temperature"]], num_sites, phys["field"], phys["coupling"])
    return conditions