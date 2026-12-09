def mask_instruction_loss(batch, pad_token_id, ignore_index=-100):
    """
    next token inputs and targets 
    L 
    input=padded[:-1]
    targets=padded[1:]
    i=ignore index 
    i +1<
    
    defination and theorems matter too to understand what are the worst case consequences you can reach, which you can avoid, probabilitically, can you mitigate some of those and if you which are acceptable worst case consequences you don't want to reach with the probability distribution. 

    intention action consequence and 

    questioning the conscience 

    definations: 

        chat template
        instruction - response - padding 
        DC              C         DC 
        0               1         0 

    """
    max_len=0
    for b in batch: 
        if len(b['tokens'])>max_len: 
            max_len=len(b['tokens'])
    
    for b in batch: 
        while len(b['tokens'])<max_len: 
            b['tokens'].append(pad_token_id)
        
    d={}
    d['inputs']=[]
    d['targets']=[]
    for b in batch: 
        d['inputs'].append(b['tokens'][:-1])
        target=b['tokens'][1:]
        for t in range(len(target)): 
            if t+1<b['instruction_length']: 
                target[t]=-100
            if target[t]==pad_token_id and target[t-1]==0 or (target[t-1]==-100 and t+1>b['instruction_length']):
                target[t]=-100

        d['targets'].append(target)

    return d 


        

            
        

    