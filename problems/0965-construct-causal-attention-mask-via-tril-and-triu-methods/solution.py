import numpy as np

def causal_mask_attention(attn_weights: np.ndarray, method: str = 'tril') -> list:
    """Apply causal masking two ways and return the resulting attention matrix as a nested list."""
    
    """
    tril

    """
    attn_weights = np.array(attn_weights, dtype=float)

    T = attn_weights.shape[0]

    if method == "tril":
        # Step 1: Create lower triangular mask
        mask = np.tril(np.ones((T, T)))

        # Step 2: Multiply attention weights with mask
        masked_attn = attn_weights * mask

        # Step 3: Normalize each row
        row_sums = masked_attn.sum(axis=1, keepdims=True)
        result = masked_attn / row_sums

    elif method == "triu":
        # Step 1: Create upper triangular boolean mask
        mask = np.triu(np.ones((T, T), dtype=bool), k=1)

        # Step 2: Convert attention weights to log scores
        scores = np.log(attn_weights)

        # Step 3: Replace future positions with -infinity
        scores[mask] = -np.inf

        # Step 4: Apply softmax
        scores = scores - np.max(scores, axis=1, keepdims=True)
        exp_scores = np.exp(scores)

        result = exp_scores / exp_scores.sum(axis=1, keepdims=True)

    else:
        raise ValueError("Method must be 'tril' or 'triu'")

    return result.tolist()
   