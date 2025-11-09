# Q2.5

import numpy as np
import random
from computeH_norm import computeH_norm
import matplotlib.pyplot as plt
from matchPics import matchPics
import cv2

def computeH_ransac(locs1, locs2):

    num_matches = locs1.shape[0]
    
    # RANSAC参数
    max_iters = 100000 # 迭代次数
    threshold = 20.0 # 阈值，过小会直接导致SVD无法收敛
    max_inliers = 0
    best_inliers_mask = None
    H_best = None

    p1_homo = np.hstack((locs1, np.ones((num_matches, 1))))

    for i in range(max_iters):
        indices = np.random.choice(num_matches, 4, replace=False)
        p1_sample = locs1[indices]
        p2_sample = locs2[indices]
        H_temp = computeH_norm(p1_sample, p2_sample)
        # print(H_temp)
        # print(p2_homo.T)
        # print(H_temp @ p2_homo.T)
        p1_transformed_homo = (H_temp @ p1_homo.T).T
        w = p1_transformed_homo[:, 2]
        p1_transformed = p1_transformed_homo[:, :2] / w[:, np.newaxis]
        errors = np.sqrt(np.sum((locs2 - p1_transformed)**2, axis=1))
        current_inliers_mask = errors < threshold
        num_inliers = np.sum(current_inliers_mask)
        if num_inliers > max_inliers:
            max_inliers = num_inliers
            best_inliers_mask = current_inliers_mask
    # print(locs1[best_inliers_mask])
    # print(locs2[best_inliers_mask])
    p1_inliers = locs1[best_inliers_mask]
    p2_inliers = locs2[best_inliers_mask]
    H_best = computeH_norm(p1_inliers, p2_inliers)
    # print(H_best)
    return H_best, best_inliers_mask

'''验证时取消注释'''
# img_from = cv2.imread('data/cv_cover.jpg')
# img_to = cv2.imread('data/cv_desk.png')

# # SIFT匹配
# locs1, locs2, kp1, kp2, matches, matches_mask_original = matchPics(img_from, img_to, method='SIFT')

# # computeH
# H_best, inliers_mask = computeH_ransac(locs1, locs2)

# matches_mask = np.array(matches_mask_original)
# passed_indices = np.where(matches_mask[:, 0] == 1)[0]
# for i, is_inlier in enumerate(inliers_mask): # mask对齐
#     if not is_inlier:
#         # 如果这个点不是 RANSAC 的内点，就在最终掩码中将它剔除
#         original_index = passed_indices[i]
#         matches_mask[original_index, 0] = 0

# # print(matches_mask)
# ransac_result_img = cv2.drawMatchesKnn(
#     img_from, kp1, 
#     img_to, kp2, 
#     matches, None,
#     matchesMask=matches_mask.tolist(), 
#     flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
# )

# plt.figure(figsize=(20, 10))
# plt.imshow(cv2.cvtColor(ransac_result_img, cv2.COLOR_BGR2RGB))
# plt.title('RANSAC Inlier', fontsize=16)
# plt.axis('off')
# plt.savefig('Task_2.5_ransac_inliers.png', dpi=150, bbox_inches='tight')
# plt.show()