### Requirements (as in txt)
opencv-python\==4.9.0.80  
numpy\==1.26.4  
open3d  
scikit-image\==0.23.2  
scipy\==1.13.0  
numba 
### Command
1. run the mainBaseline.py, and automatically generate **normal.mat**, **normal.png** using PMS, robustPMS and PCA methods. 
2. Then the script generates mesh based on the Normal from robustPMS, because the result from PMS and PCA seem very similar. The mesh files are stored in **.ply**.
### Key points
+ key parameters: threshold in robust PMS in myRobustPMS.py which determines the boundary of "shadow" and "hightlight"
+ the load_datadir_re.py is modified to normalize RGB channel using the data from light_intensities.txt
### Gen AI usage
the open3d parts in mydepth2mesh.py and fourier transform part in mynormal2depth.py are generated Gemini since I have no experience in this lib.