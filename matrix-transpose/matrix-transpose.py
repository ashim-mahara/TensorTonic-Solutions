import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """
    # Write code here
    ret_val = np.empty_like(np.array(A))
    ret_val = ret_val.reshape(ret_val.shape[1], ret_val.shape[0])
    
    for i, j_matrix in enumerate(A):
        ret_val[:, i] = j_matrix
        # for j, val in enumerate(j_matrix):
            # ret_val[j, i] = val
    return ret_val