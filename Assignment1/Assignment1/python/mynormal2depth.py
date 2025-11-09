import numpy as np
def mynormal2depth(normal, data):
    """
    This function implements the normal to depth.
    """
    height, width, _ = normal.shape
    
    # calculate (p, q)
    nx = normal[:, :, 0]
    ny = normal[:, :, 1]
    nz = normal[:, :, 2]
    
    p = np.divide(nx, nz, out=np.zeros_like(nx), where=nz != 0)
    q = np.divide(ny, nz, out=np.zeros_like(ny), where=nz != 0)
    
    # apply the mask
    p[~data.mask] = 0
    q[~data.mask] = 0

    # fourier transform
    p_hat = np.fft.fft2(p)
    q_hat = np.fft.fft2(q)

    # (ωx, ωy)
    omega_x = np.fft.fftfreq(width)
    omega_y = np.fft.fftfreq(height)
    
    # meshgrid to establish 2d grid
    omega_x_grid, omega_y_grid = np.meshgrid(omega_x, omega_y)

    # Frankot-Chellappa
    # -i*ωx*P_hat - i*ωy*Q_hat
    fenzi = -1j * omega_x_grid * p_hat - 1j * omega_y_grid * q_hat
    
    # ωx² + ωy²
    fenmu = omega_x_grid**2 + omega_y_grid**2

    Z_hat = np.divide(fenzi, fenmu, out=np.zeros_like(fenzi), where=fenmu != 0)

    # Inverse Fourier Transform
    z = np.fft.ifft2(Z_hat)

    depth_map = np.real(z)

    return depth_map