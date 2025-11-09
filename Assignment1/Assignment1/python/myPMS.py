import numpy as np
import scipy
import os
from PIL import Image
def myPMS(data,resize):
    """
    This function implements the Least Squares-Based Photometric Stereo algorithm.
    """
    height, width = resize
    
    # greyscale
    I = data.imgs # 515*512
    # print(I.shape) (262144, 96)
    
    # light directions(read txt)
    L = data.L.T # (n, 3)
    # print(L.shape) (96, 3)
    
    # lstsq solve g(rho*n) matrix, automatically using  Least Squares
    g, _, _, _ = np.linalg.lstsq(L, I.T, rcond=None)
    
    # seperate rho and n
    rho = np.linalg.norm(g, axis=0)
    Normal = np.divide(g, rho, out=np.zeros_like(g), where=rho!=0)

    Normal = Normal.T.reshape(height, width, 3)
    # print("Unique values in data.mask:", np.unique(data.mask, return_counts=True))
    # apply mask
    Normal[data.mask == 0] = [0, 0, 0]
    # print("Unique values in Normal after masked:", np.unique(Normal, return_counts=True))

    return Normal