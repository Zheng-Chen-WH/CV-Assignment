import numpy as np
def myPCA(data, resize):
    """
    This function implements the PCA based Photometric Stereo
    """
    height, width = resize

    I = data.imgs.T # (96, 262144)
    
    # SVD
    # U: (96, 96), s: (96,), Vt: (262144, 262144) -> full_matrices=False
    U, s, Vt = np.linalg.svd(I, full_matrices=False)
    # print(s)

    # pick the first 3 PC
    rank = 3
    U_k = U[:, :rank]       # (96, 3)
    s_k = s[:rank]          # (3,)
    Vt_k = Vt[:rank, :]     # (3, 262144)

    '''
    I ≈ U_k * diag(s_k) * Vt_k
    I = L * g
    L_approx = U_k
    g_approx = diag(s_k) * Vt_k
    '''
    L_approx = U_k
    g_approx = np.diag(s_k) @ Vt_k # @ 是矩阵乘法运算符

    # calculate A
    # L_known ≈ L_approx * A
    L_known = data.L.T
    
    # lstsq for A
    A, _, _, _ = np.linalg.lstsq(L_approx, L_known, rcond=None)

    # g = A⁻¹ * g_approx
    A_inv = np.linalg.inv(A)
        
    g = A_inv @ g_approx  # Shape: (3, 262144)
    
    # same as PMS
    rho = np.linalg.norm(g, axis=0)
    Normal = np.divide(g, rho, out=np.zeros_like(g), where=rho!=0)

    Normal = Normal.T.reshape(height, width, 3)
    # print("Unique values in data.mask:", np.unique(data.mask, return_counts=True))
    # apply mask
    Normal[data.mask == 0] = [0, 0, 0]
    # print("Unique values in Normal after masked:", np.unique(Normal, return_counts=True))

    return Normal