import numpy as np
def myRobustPMS(data, resize):
    """
    This function implements the Robust Photometric Stereo algorithm.
    """
    height, width = resize
    num_pixels = height * width
    
    # I and L
    I = data.imgs  # (num_pixels, num_images) -> (262144, 96)
    L = data.L.T   # (num_images, 3) -> (96, 3)
    
    # define threshold，greyscale is valid if between lower_bound and upper_bound
    # print(np.max(I))
    # need to adjust the parameter due to the result
    lower_bound = 0.01 * np.max(I)
    upper_bound = 0.95 * np.max(I)
    
# generate mask for valid elememnt in I
    mask_I = (I > lower_bound) & (I < upper_bound)
    # print(mask_I.shape) (262144, 96)
    
    # initialize g
    g = np.zeros((num_pixels, 3))
    
    for i in range(num_pixels):
        # pixel i in all images
        valid_indices = mask_I[i] # (1,96)
        
        # use boolean indices in mask_I
        L_valid = L[valid_indices] # only use valid light direction in the 96 images
        I_valid = I[i, valid_indices]

        # only sole pixels with enough data
        if L_valid.shape[0] >= 3:
            # lstsq
            g_i, _, _, _ = np.linalg.lstsq(L_valid, I_valid, rcond=None)
            g[i, :] = g_i
        # else: g[i, :] stays [0, 0, 0]

    # print(g.shape)
    # print("Unique values in data.mask:", np.unique(g, return_counts=True))        
    # same as PMS
    g = g.T  # Shape: (3, num_pixels) -> (3, 262144)
    
    # seperate rho and n
    rho = np.linalg.norm(g, axis=0)
    Normal = np.divide(g, rho, out=np.zeros_like(g), where=rho!=0)

    Normal = Normal.T.reshape(height, width, 3)
    # print("Unique values in data.mask:", np.unique(data.mask, return_counts=True))
    # apply mask
    Normal[data.mask == 0] = [0, 0, 0]
    # print("Unique values in Normal after masked:", np.unique(Normal, return_counts=True))

    return Normal