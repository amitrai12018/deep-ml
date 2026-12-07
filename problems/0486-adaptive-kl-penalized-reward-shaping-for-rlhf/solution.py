import numpy as np

def adaptive_kl_penalized_reward(rewards, log_probs_policy, log_probs_reference, beta, kl_target, beta_update_factor=1.5):
    """
    Compute KL-penalized shaped rewards with adaptive beta adjustment.

    Args:
        rewards: list of scalar rewards for each response
        log_probs_policy: list of lists, per-token log-probs under policy for each response
        log_probs_reference: list of lists, per-token log-probs under reference for each response
        beta: KL penalty coefficient
        kl_target: target KL divergence for adaptive adjustment
        beta_update_factor: multiplicative factor for beta adjustment (default 1.5)

    Returns:
        dict with 'per_response_kl', 'mean_kl', 'shaped_rewards', 'updated_beta'

    """
    rewards = np.array(rewards)

    sum_kl = np.array([
        np.sum(np.array(p) - np.array(r))
        for p, r in zip(log_probs_policy, log_probs_reference)
    ])

    mean_kl = np.mean(sum_kl)

    shaped_rewards = rewards - beta * sum_kl

    if mean_kl > 1.5 * kl_target:
        beta *= beta_update_factor

    elif mean_kl < kl_target / 1.5:
        beta /= beta_update_factor

    return {
        "per_response_kl": np.round(sum_kl, 4).tolist(),
        "mean_kl": round(float(mean_kl), 4),
        "shaped_rewards": np.round(shaped_rewards, 4).tolist(),
        "updated_beta": round(float(beta), 4)
    }