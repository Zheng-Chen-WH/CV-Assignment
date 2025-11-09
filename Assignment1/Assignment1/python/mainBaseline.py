import os
from load_datadir_re  import load_datadir_re, save_result
from myPMS import myPMS
from myPCA import myPCA
from myRobustPMS import myRobustPMS
from mynormal2depth import mynormal2depth
from mydepth2mesh import mydepth2mesh

dataFormat = 'PNG'

dataNameStack = ['bear', 'cat', 'pot', 'buddha']

for testId in range(4):
   dataName = f"{dataNameStack[testId]}{dataFormat}"
   datadir = os.path.join('../pmsData', dataName)
   bitdepth = 16
   gamma = 1
   resize = (512,512)
   '''original load_datadir_re didn't load the light_intensity.txt, so I changed it
      now the load_datadir_re normalize RGB and still output greyscale'''
   data = load_datadir_re(datadir, bitdepth, resize, gamma)

   # # 1.2.1  Least Squares-Based Method
   # Normal = myPMS(data, resize)
   # #  save Normal mat and png file to results folder
   # save_result(Normal, f'{dataNameStack[testId]}_PMS')

   # 1.2.1  Robust Photometric Stereo
   Selected_Normal = myRobustPMS(data,resize)
   save_result(Selected_Normal, f'{dataNameStack[testId]}_robustPMS')
   
   # # 1.2.2 PCA-Based Method
   # Normal = myPCA(data, resize)
   # save_result(Normal, f'{dataNameStack[testId]}_PCA')

   # 1.2.3 Calculate the depth map and convert it into mesh (based on robust_PMS normal)
   depth_map = mynormal2depth(Selected_Normal, data)
   # print(depth_map)

   # 1.2.3 Convert PC to mesh and save results mesh in standard mesh format
   mydepth2mesh(Selected_Normal, depth_map, data, f'results/{dataNameStack[testId]}.ply')
