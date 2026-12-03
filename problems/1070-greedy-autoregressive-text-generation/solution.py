import numpy as np

def generate_greedy(model, idx: list, max_new_tokens: int, context_size: int) -> list:
    for _ in range(max_new_tokens):
        # 1. Crop to the last context_size tokens
        idx_cond = np.array([idx[-context_size:]], dtype=np.int64)

        # 2. Get model predictions
        logits = model(idx_cond)
        # print(logits.shape)

        # 3. Select logits at the last time step
        logits = logits[:, -1, :]

        # 4. Select the token with the highest logit
        idx_next = np.argmax(logits, axis=-1)

        # 5. Append the predicted token
        idx.append(int(idx_next[0]))

    return idx

             

                