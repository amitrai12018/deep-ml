def build_chat_prompt(messages, add_generation_prompt: bool) -> str:
    """
    Construct a Qwen3-style chat prompt from a list of role/content messages.

    Args:
        messages: list of dicts with keys 'role' and 'content'.
        add_generation_prompt: if True, append an open assistant header for generation.

    Returns:
        The formatted prompt string.
    """
    allowed_roles = {"system", "user", "assistant"}

    blocks = []

    for message in messages:
        role = message["role"]
        content = message["content"]

        if role not in allowed_roles:
            raise ValueError(f"Invalid role: {role}")

        block = f"<|im_start|>{role}\n{content}<|im_end|>"
        blocks.append(block)

    prompt = "\n".join(blocks)

    if add_generation_prompt:
        if prompt:
            prompt += "\n"
        prompt += "<|im_start|>assistant\n"

    return prompt

    pass
