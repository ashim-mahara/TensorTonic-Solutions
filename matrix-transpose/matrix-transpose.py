import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """
    # Write code here
    ret_val = np.empty_like(np.array(A))
    x_shape, y_shape = ret_val.shape
    ret_val = ret_val.reshape(y_shape, x_shape)
    
    for i, j_matrix in enumerate(A):
        ret_val[:, i] = j_matrix
    return ret_val