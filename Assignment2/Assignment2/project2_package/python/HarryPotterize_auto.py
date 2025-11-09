# Q2.6

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matchPics import matchPics
from computeH_ransac import computeH_ransac
from compositeH import compositeH
import os

# Load images
cv_img = cv2.imread('data/cv_cover.jpg')
desk_img = cv2.imread('data/cv_desk.png')
hp_img = cv2.imread('data/hp_cover.jpg')

# Extract features and match
locs1, locs2, kp1, kp2, matches, matches_mask_list = matchPics(cv_img, desk_img, method='SIFT')
print(locs1.shape[0])
matches_img_before_ransac = cv2.drawMatchesKnn(
    cv_img, kp1, 
    desk_img, kp2, 
    matches, None, 
    matchesMask=matches_mask_list,
    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
)

plt.figure(figsize=(20, 10))
plt.imshow(cv2.cvtColor(matches_img_before_ransac, cv2.COLOR_BGR2RGB)) # 从BGR转为RGB以正确显示
plt.title("Input to RANSAC")
plt.show()


# Compute homography using RANSAC
bestH2to1, inlier_mask = computeH_ransac(locs1, locs2)
# print(bestH2to1)
bestH2to1 = np.linalg.inv(bestH2to1)
# Scale harry potter image to template size
h, w, _ = cv_img.shape
scaled_hp_img = cv2.resize(hp_img, (w, h))
# scaled_hp_img = cv2.resize(hp_img, (desk_img.shape[1], desk_img.shape[0])) # 不是书桌的大小

# warped_hp_img = warpH(scaled_hp_img, bestH2to1, desk_img.shape)
# cv2.imshow('Warped Image', warped_hp_img)
# cv2.waitKey(0)

# Display composite image
composite_img = compositeH(bestH2to1, desk_img, scaled_hp_img)
output_filename = 'Task_2.6_HarryPotterized.png'
output_folder = './results' 
if not os.path.exists(output_folder):
    os.makedirs(output_folder) 
output_path = os.path.join(output_folder, output_filename)
cv2.imwrite(output_path, composite_img)
cv2.imshow('Harry Potterized Desk', composite_img)
cv2.waitKey(0)
cv2.destroyAllWindows()
