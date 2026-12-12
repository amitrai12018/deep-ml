def assistant_loss_mask(turns, mode):
    if mode not in ("final", "assistant"):
        raise ValueError("mode must be 'final' or 'assistant'")

    # Find the index of the final assistant turn.
    final_idx = -1
    if mode == "final":
        for i, (role, _) in enumerate(turns):
            if role == "assistant":
                final_idx = i

    mask = []

    for i, (role, n_tokens) in enumerate(turns):
        if role == "assistant" and (mode == "assistant" or i == final_idx):
            mask.extend([1] * n_tokens)
        else:
            mask.extend([0] * n_tokens)

    return mask


def apply_label_mask(token_ids, mask):
    return [
        token_id if keep else -100
        for token_id, keep in zip(token_ids, mask)
    ]


def unroll_assistant_turns(token_ids, turns):
    results = []
    offset = 0

    for role, n_tokens in turns:
        end = offset + n_tokens

        if role == "assistant":
            input_ids = token_ids[:end]

            labels = (
                [-100] * offset
                + token_ids[offset:end]
            )

            results.append((input_ids, labels))

        offset = end

    return results