### Command
1. Task 2.1: Run main.py to generate matching results in the ./results directory.
2. Task 2.2: Run briefRotTest.py to generate matching results for rotated images in the results directory. This includes a bar chart of rotation angle-match success rate, and a feature-point correspondence image for every 30 degrees of rotation. The SIFT method can be enabled for comparison with BRIEF by modifying the parameters on line 44.
3. Task 2.3: Run computeH.py. Uncomment the test code at the bottom to generate a comparison between the result processed by the H matrix and matchpics in the original directory (not in ./results).
4. Task 2.4: Run computeH_norm.py. Uncomment the test code at the bottom to generate a comparison between the result processed by the H matrix (using the normalization method) and matchpics in the original directory (not in ./results).
5. Task 2.5: Run computeH_ransac.py. Uncomment the test code at the bottom to generate a comparison between the result processed by the H matrix (using the RANSAC method) and matchpics in the original directory (not in ./results). Note: The minimum threshold found during testing was 20 pixels; SVD fails to converge with smaller values.
6. Task 2.6: Run HarryPotterize_auto.py to generate the cover replacement image. Due to the randomness of RANSAC, the quality of the replacement may vary. The result saved in the folder is the best one achieved.
### Gen AI usage
Gemini 2.5 Pro was used to assist in the debugging process for computeH_ransac.py and HarryPotterize_auto.py.