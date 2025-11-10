# Assignment 3 - SfM Project

CHEN Zheng, 21286683          

## Requirements

### Environment
- Python 3.8+
- OpenCV 4.5+
- NumPy 1.20+
- SciPy 1.7+
- Matplotlib 3.3+

### Installation
```
pip install opencv-python opencv-contrib-python numpy scipy matplotlib
```

## File list
```
project3_sfm/
├── main.py                 # Main pipeline       
├── feature_matching.py     # Feature detection and matching        
├── essential_matrix.py     # Essential matrix estimation       
├── pose_estimation.py      # Camera pose recovery       
├── triangulation.py        # 3D point triangulation        
├── pnp.py                  # PnP solver        
├── bundle_adjustment.py    # Bundle adjustment optimization        
├── visualization.py        # 3D visualization         
├── utils.py                # Utility functions        
├── data/                   # Dataset directory (placeholder)         
│   └── templeRing/         # Temple Ring dataset   
│   └── trex/               # llff-trex dataset    
│   └── fern/               # llff-fern dataset
├── result/                 # Results
└── README.md               # This file    
```    
## Usage
### Basic command
Basic Usage (OpenCV Functions)
```
python python/main.py --data_path data/templeRing
```
Manual Implementation    
```
python python/main.py --data_path data/templeRing --manual
```
Change LLFF downsample factor  
```
python python/main.py --data_path data/fern --downsample 8
```
### Expected Output
The program will create several directories named after the dataset under an result directory, each containing:

+ 3d_reconstruction.png - Static 3D visualization of camera and 3D points sequence    
+ camera_trajectory.png - Camera trajectory         
+ points_3d.npy - Reconstructed 3D points      
+ camera_poses.npy - Estimated camera poses       
### Console Output  
The program will print:    
+ Selected pair of images for initialization
+ Normalization factor
+ Effect of non-linear optimization function
+ Number of newly added 3D points    
+ BA results (from least_squares optimization)              
+ Rotation and Translation RMSE (if ground truth available)
+ Reconstruction statistics

### Key parameters
+ main.py:
  + change file names in self.visualize (line 431) to save pics and nparray with other names
  + change several variables between line 34-40 in initialization
  + search for "use_manual" to manually activate `estimate_essential_matrix_manual` and `solve_pnp_manual`
    + reasons of deactivating these two functions are in next chapter. 

## Features
+ Automatically decide the **best initialization pair of images**
+ Self detect dataset type and load camera intrinsics and ground truth data if any
+ Use sparse matrix to accelerate Bundle Adjustment

## Result and Bonus
I achieved 4 functions manually, and carried out ablation studies on templeRing dataset of all 4 functions. The results are as follows, images are in `result/templeR`.
### Manual functions
+ **estimate_essential_matrix_manual** in essential_matrix.py
  + Works poorly, the results are competely different from cv2.findEssentialMat.
  + This function influences the normalization factor and further influences the distribution of 3D points.     
  + Activating this function will cause the 3D points cloud to look like a "comet tail", all in a cone-like area
  + The result of points cloud is in the result/templeR/3d_reconstruction_manual_essentialmatrix.png
+ **recover_pose_manual** in pose_estimation.py
  + Works well, the output is almost the same as cv2.recoverPose
+ **triangulate_points_manual** in triangulization.py
  + Works well, the output is almost the same as cv2.triangulatePoints
+ **solve_pnp_manual** in pnp.py
  + Sometimes works well but works poorly in other time.
  + Tends to cause too much points unmatched.   
  + Activating this function will cause the final point clouds to be correct in shape but much sparser.

The key results are as the table below.

| Manual function   | Normalization factor | No. of registered cameras| No. of 3D points|Shape of points cloud|
| :-----: | :--: | :-------: | :-------: | :-------: |
| CV2   |  2.746  | 46     |~37000 |Scaled down of original temple|
| estimate_essential_matrix_manual   |  **0.394**  | 46     |~31000|**"comet tail"**|
| recover_pose_manual   |  2.746  | 46     |~37000|Scaled down of original temple|
| triangulator_manual   |  2.746  | 46     |~37000|Scaled down of original temple|
| solve_pnp_manual   |  2.746  | **9**     |**~3500**|Scaled down of original temple but **sparser**|

> The running time of `trex` and `fern` is too long, so the ablation study is conducted only on the `templeR` dataset.    
> I believe the results should be the same.     

### Non-linear optimization
Non-linear optimization are achieved in PnP and triangulation by minimizing reprojection error, automatically used in the manual mode.     
The results of optimization are shown in the Console Output. They seem good although the PnP is wrong from the beginning.

### Result of llff dataset
The downsample factor is 8 for `trex` datasets and 4 for `fern` dataset. Results are as follows.    
+ As mentioned abouve, I didn't apply manual functions on these two datasets because they're too time-consuming.    
+ The RMSE between prediction and ground truth value are also calculated as requested in the pdf.    

| Dataset | Downsample factor  | No. of registered cameras| No. of 3D points|Shape of points cloud| Rotation RMSE| Translation RMSE|
| :-----: | :-------:| :-------: | :-------: | :-------: |:-------: |:-------: |
| `trex` |8|    55  |51419 |can roughly recognize the dinosaur's legs, spine, tail and head|2.006362|4.717200|
| `fern` |4|   20  |18946|can roughly recognize the fern's leaves and stem|2.015287|5.020972|

Due to the time-consuming problem, full results will be later uploaded to my [github](https://github.com/Zheng-Chen-WH/CV-Assignment).   

### Analysis
The quality of 3D points cloud is much worse than the templeR dataset. The reason is that there're too many edges and corners in the image to precisely match points on the mainbody. As shown in the result, the most recognizable parts are those edges with highest contrast. For example, the edge of leaves, stem of the fern; the edge of basin; the main bones of the dinosaur.

## AI usage
+ Use Claude 4.5 for debugging (mostly useless)
+ Use gemini to deal with camera pose and gt pose alignment problem