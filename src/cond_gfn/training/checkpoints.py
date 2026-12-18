"""
Save everything in the state needed to continue training in case of a runtime issue or other run failure. 
"""
import random
import torch

def save_checkpoint(path, policy, optimizer, stream, generator, step, elapsed, config):
    """
    At each checkpoint, save the state, elapsed seconds, etc. 
    This checkpoint may be overkill, but I want to make sure that I save ALL data while training 
    so I don't have to do re-runs, including runtimes in detail. 
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    state = {
        "model": policy.state_dict(), "optimizer": optimizer.state_dict(),
        "stream": stream.state_dict(), "sampling_rng": generator.get_state(),
        "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "step": step, "elapsed_seconds": elapsed, "config": config,
    }

    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def load_checkpoint(path, policy, optimizer, stream, generator):
    """
    Load checkpoints
    """
    state = torch.load(path, map_location="cpu", weights_only=False)
    policy.load_state_dict(state["model"])
    if optimizer is not None: # Need to handle None case for optimizer.load_state_dict(state["optimizer"])
        optimizer.load_state_dict(state["optimizer"])
        stream.load_state_dict(state["stream"])
        generator.set_state(state["sampling_rng"])
        torch.set_rng_state(state["torch_rng"])
        random.setstate(state["python_rng"])
        if state["cuda_rng"] and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    return state
