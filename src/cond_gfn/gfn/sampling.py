"""Fixed-order generation and the original batched-prefix trajectory scoring."""
import torch
from cond_gfn.gfn.trajectories import Trajectory
from cond_gfn.ordering.fixed import assignment_order
from cond_gfn.policies.backward import undo_last_log_prob
from cond_gfn.tasks.spin_assignment import SpinAssignment


def trajectory_log_prob(policy, spins, fields, couplings, order=assignment_order):
    """Return terminal log PF and empty-state log Z, preserving gradients."""
    batch_size, num_sites = spins.shape
    sites = torch.tensor(order(num_sites), device=spins.device)
    ranks = torch.empty_like(sites)
    ranks[sites] = torch.arange(num_sites, device=spins.device)
    known = (ranks[None, :] < torch.arange(num_sites, device=spins.device)[:, None]).to(fields)
    masks = known[None].expand(batch_size, -1, -1)
    partial_spins = spins[:, None, :] * masks
    logits, log_normalizers = policy(
        fields[:, None, :].expand(-1, num_sites, -1).reshape(-1, num_sites),
        couplings[:, None].expand(-1, num_sites).reshape(-1),
        partial_spins.reshape(-1, num_sites), masks.reshape(-1, num_sites))
    logits = logits.reshape(batch_size, num_sites, num_sites, 2)
    steps = torch.arange(num_sites, device=spins.device)
    selected_logits = logits[:, steps, sites, :]
    actions = ((spins[:, sites] + 1) / 2).long()
    step_log_prob = selected_logits.log_softmax(-1).gather(-1, actions[..., None]).squeeze(-1)
    return step_log_prob.sum(-1), log_normalizers.reshape(batch_size, num_sites)[:, 0]


def score_trajectory(policy, spins, fields, couplings, order=assignment_order):
    forward, normalizer = trajectory_log_prob(policy, spins, fields, couplings, order)
    return Trajectory(spins, forward, undo_last_log_prob(forward), normalizer)


@torch.no_grad()
def sample(policy, fields, couplings, generator, task=None, order=assignment_order):
    """
    Generate sequentially
    """
    task = task if task is not None else SpinAssignment(fields.shape[1])
    spins, known_mask = task.initial_state(len(fields), fields.device)
    for site in order(fields.shape[1]):
        logits, _ = policy(fields, couplings, spins, known_mask)
        actions = torch.multinomial(logits[:, site].softmax(-1), 1, generator=generator)
        task.assign(spins, known_mask, site, actions.squeeze(-1).float() * 2 - 1)
    return spins
