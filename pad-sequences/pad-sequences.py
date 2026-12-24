import numpy as np

def pad_sequences(seqs: list, pad_value: int = 0, max_len: int | None = None) -> np.ndarray:
    """
    Returns: np.ndarray of shape (N, L) where:
      N = len(seqs)
      L = 0 for an empty batch. Otherwise use max_len or, if omitted, the longest sequence length.
    """
    # Your code here
    
    N = len(seqs)
    
    if N == 0:
        return np.empty((0,0), dtype=int)

    if max_len is None:
        # trunc = True
        max_len = max([len(x) for x in seqs]) 

    ret_val = np.full((N, max_len), pad_value)
    
    for i, row in enumerate(seqs):
        
        ret_val[i, :len(row)] = row[:max_len]

    return ret_val