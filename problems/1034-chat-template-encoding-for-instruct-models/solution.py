def encode_chat(user_message: str, system_message: str = None) -> list:
    """
    Build a Llama-3-style chat template token sequence.

    Args:
        user_message: the user's message (string)
        system_message: optional system message (string). If None, use
            "You are a helpful assistant.".

    Returns:
        A list of integer token IDs.

        input: 
    
    role headers , 
    """
    def encode(text): 
        if text==None: 
            text="You are a helpful assistant."
        return [ord(c) for c in text]
    l=[1,2]
    l+=encode("system")
    l+=[3]
    l+=encode("\n\n")
    l+=encode(system_message)
    l+=[4]
    l+=[2]
    l+=encode("user")
    l+=[3]
    l+=encode("\n\n")
    l+=encode(user_message)
    l+=[4]
    l+=[2, 97, 115, 115, 105, 115, 116, 97, 110, 116, 3, 10, 10]
    return l


    