import numpy as np

def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """
    Returns a NumPy array of shape (seq_len, d_model).
    """
    # Write code here

    ret_val = np.empty((seq_len, int(np.ceil(np.array(d_model/2)))))

    i, j = np.ogrid[:seq_len, :d_model]

    def sin(pos, feat_i):
        return np.sin(pos / (base ** (feat_i / d_model)))

    def cos(pos, feat_i):
        return np.cos(pos / (base ** (np.clip(0, feat_i - 1, None) / d_model)))
    
    ret_val = np.where(j%2 == 0, sin(i, j), cos(i, j))
    
    return ret_val