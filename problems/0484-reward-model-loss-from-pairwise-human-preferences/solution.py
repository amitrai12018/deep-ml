import numpy as np

def reward_model_loss(chosen_rewards: list, rejected_rewards: list, margin: float = 0.0) -> dict:
    """
    Compute reward model loss from pairwise human preferences.
    
    Args:
        chosen_rewards: Reward scores for preferred responses
        rejected_rewards: Reward scores for non-preferred responses
        margin: Minimum desired gap between chosen and rejected scores
    
    Returns:
        Dictionary with 'loss' (float) and 'accuracy' (float)
    """
    l=len(chosen_rewards)
    chosen_rewards=np.array(chosen_rewards)
    rejected_rewards=np.array(rejected_rewards)
    loss=float(round(-1*np.sum(np.log(1/(1+np.exp(-(chosen_rewards-rejected_rewards-margin)))))/l,4))
    accuracy=float(np.round(np.sum(chosen_rewards-rejected_rewards>margin)/l,4))
    return {"loss":loss,"accuracy":accuracy}

