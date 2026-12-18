"""
Validate Congig Files: A sanity-checker for the config file

Raises useful errors when the config file is not in a valid format. 
This is very useful for testing. 
"""
from pathlib import Path

def validate_config(config):
    """
    A sanity-checker for the config file - raises useful errors when the config file is not in a valid format. 
    """
    backbones = config["model"]["backbones"]
    if not backbones:
        raise ValueError("Choose at least one distinct backbone.")
    seeds = config["seeds"]
    if not seeds:
        raise ValueError("Provide distinct seeds.")
    training, data = config["training"], config["data"]
    if training["lr"] <= 0:
        raise ValueError("Require lr > 0.")
    if training["max_steps"] < training["steps"]:
        raise ValueError("Max training steps must be at least steps.")
