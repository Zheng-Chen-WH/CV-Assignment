import numpy as np
from PIL import Image
import os
import scipy

def load_datadir_re(datadir, bitDepth, resize, gamma, load_imgs=True, load_mask=True, white_balance=[1,1,1]):
    """
    Load photometric stereo data from the given directory.
    """
    # If white_balance is a vector, convert it to a diagonal matrix
    if isinstance(white_balance, (list, tuple, np.ndarray)) and len(white_balance) == 3:
        white_balance = np.diag(white_balance)
    
    # Build data structure
    data = type('data', (object,), {})()  # Create an empty class instance
    data.L = np.loadtxt(os.path.join(datadir, 'light_directions.txt'))
    data.intensities = np.loadtxt(os.path.join(datadir, 'light_intensities.txt')).T # (3, 96)
    
    # Ensure data.L is a 2D array so we can perform matrix multiplication correctly
    if data.L.ndim == 1:
        data.L = data.L.reshape(-1, 3)
    
    # Perform matrix multiplication to apply white balance
    data.L = np.dot(data.L, white_balance).T

    # Read filename list
    with open(os.path.join(datadir, 'filenames.txt'), 'r') as f:
        data.filenames = [os.path.join(datadir, line.strip()) for line in f.readlines()]
    
    # Load mask image if needed
    if load_mask and not hasattr(data, 'mask'):
        data.mask = np.array(Image.open(os.path.join(datadir, 'mask.png')))
        # print("Unique values in data.mask:", np.unique(data.mask, return_counts=True))
        data.mask = np.array(Image.fromarray(data.mask).resize(resize, Image.NEAREST))
        data.mask = data.mask[:,:,None]
        # data.mask = data.mask[:,:,0] 
        data.mask = data.mask.reshape((-1, 1))
        data.foreground_ind = np.where(data.mask != 0)[0]
        data.background_ind = np.where(data.mask == 0)[0]
        data.mask = data.mask.reshape(resize[0],resize[1])
    # Load images if needed
    if load_imgs and not hasattr(data, 'imgs'):
        data.imgs = None
        for i, filename in enumerate(data.filenames):
            img = Image.open(filename)
            img = img.resize(resize, Image.NEAREST)
            img = np.array(img)
            
            # Apply gamma correction
            img = (img / 255.0) ** gamma
            # img = (img * 255).astype(np.uint8)

            '''normalize RGB using light intensity data'''
            current_intensity = data.intensities[:, i] # (3,)
            normalized_img = np.divide(img, current_intensity, out=np.zeros_like(img), where=current_intensity!=0)
            img = normalized_img.mean(axis=2)
            
            if data.imgs is None:
                height, width = img.shape
                img = img.reshape((-1,1))
                data.imgs = img.reshape((-1, 1))
            else:
                data.imgs = np.append(data.imgs, img.reshape((-1, 1)), axis=1)
                # data.imgs.append(img)
    
    return data

def save_result(Normal, file_name):
    result_directory = 'results'
    if not os.path.exists(result_directory):
        os.makedirs(result_directory)
        print(f"Created directory: '{result_directory}'")

    # save as .mat file
    mat_filepath = os.path.join(result_directory, f'{file_name}.mat')
    scipy.io.savemat(mat_filepath, {'Normal': Normal})
    # print(f"Successfully saved raw data to: {mat_filepath}")


    # save as png
    png_filepath = os.path.join(result_directory, f'{file_name}.png')

    # map [-1, 1] to [0, 255]
    Normal_for_saving = (Normal + 1.0) * 127.5

    # change float to int
    Normal_uint8 = Normal_for_saving.astype(np.uint8)

    # generate img from np array
    img_to_save = Image.fromarray(Normal_uint8)
    img_to_save.save(png_filepath)
    # print(f"Successfully saved image to:{png_filepath}")

