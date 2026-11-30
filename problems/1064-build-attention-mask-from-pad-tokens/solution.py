import numpy as np

def build_attention_mask(token_ids: np.ndarray, pad_token_id: int) -> np.ndarray:
    """
    Build a binary attention mask from padded token ids.

    Args:
        token_ids: array of shape (batch_size, seq_len)
        pad_token_id: integer id used for padding

    Returns:
        Integer mask array of shape (batch_size, seq_len) with 1 for real
        tokens and 0 for padding positions.
    """
    for i in range(len(token_ids)): 
        for j in range(len(token_ids[0])): 
            if token_ids[i,j]==pad_token_id: 
                token_ids[i,j]=0
            else: 
                token_ids[i,j]=1
    
    return token_ids