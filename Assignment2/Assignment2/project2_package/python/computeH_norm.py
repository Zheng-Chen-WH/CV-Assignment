# Q2.4

import numpy as np
from computeH import computeH
from matchPics import matchPics
import matplotlib.pyplot as plt
import cv2
# !!! YOU CAN USE np.linalg.svd()

def computeH_norm(x1, x2):
    # Compute centroids of the points
    centroid1 = np.mean(x1, axis=0)
    centroid2 = np.mean(x2, axis=0)

    # Shift the origin of the points to the centroid
    shifted_x1 = x1 - centroid1
    shifted_x2 = x2 - centroid2

    # Normalize the points so that the average distance from the origin is equal to sqrt(2)
    avg_dist1 = np.mean(np.sqrt(np.sum(shifted_x1**2, axis=1)))
    scale1 = np.sqrt(2) / avg_dist1

    avg_dist2 = np.mean(np.sqrt(np.sum(shifted_x2**2, axis=1)))
    scale2 = np.sqrt(2) / avg_dist2

    # Similarity transform 1
    T1 = np.array([
        [scale1, 0,      -scale1 * centroid1[0]],
        [0,      scale1, -scale1 * centroid1[1]],
        [0,      0,      1]
    ])

    # Similarity transform 2
    T2 = np.array([
        [scale2, 0,      -scale2 * centroid2[0]],
        [0,      scale2, -scale2 * centroid2[1]],
        [0,      0,      1]
    ])

    # Compute Homography
    x1_homo = np.hstack((x1, np.ones((x1.shape[0], 1))))
    x1_norm_homo = (T1 @ x1_homo.T).T
    x2_homo = np.hstack((x2, np.ones((x2.shape[0], 1))))
    x2_norm_homo = (T2 @ x2_homo.T).T
    x1_norm = x1_norm_homo[:, :2] / x1_norm_homo[:, [2]]
    x2_norm = x2_norm_homo[:, :2] / x2_norm_homo[:, [2]]
    H_norm = computeH(x1_norm, x2_norm)

    # Denormalization
    T1_inv = np.linalg.inv(T1)
    H2to1 = T1_inv @ H_norm @ T2

    return H2to1

'''需要验证时取消注释'''
# img_from = cv2.imread('data/cv_cover.jpg')
# img_to = cv2.imread('data/cv_desk.png')

# # SIFT匹配
# locs1, locs2, _, _, _, _ = matchPics(img_from, img_to, method='SIFT')

# # computeH
# H2to1 = computeH_norm(locs1, locs2)

# # 随机选点验证
# num_test_points = 10
# random_indices = np.random.choice(locs1.shape[0], num_test_points, replace=False)

# p1_test = locs1[random_indices]
# p2_test = locs2[random_indices]

# H1to2 = np.linalg.inv(H2to1)
# p1_test_homo = np.hstack((p1_test, np.ones((num_test_points, 1))))

# # print(p1_transformed_homo)
# p1_transformed_homo = (H1to2 @ p1_test_homo.T).T
# p1_transformed = p1_transformed_homo[:, :2] / p1_transformed_homo[:, [2]]

# # Matplotlib 使用 RGB 颜色顺序，而 OpenCV 使用 BGR，所以需要转换
# img_dest_rgb = cv2.cvtColor(img_to, cv2.COLOR_BGR2RGB)

# plt.figure(figsize=(14, 10))
# plt.imshow(img_dest_rgb)
# plt.title('computeH verification', fontsize=14)

# # 正确的对应点为大的蓝色圆圈
# plt.scatter(p2_test[:, 0], p2_test[:, 1], c='cyan', s=120, marker='o', 
#             label='Ground Truth Points in p2', alpha=0.8, edgecolors='black')

# # 变换过来的点为小的红色'x'
# plt.scatter(p1_transformed[:, 0], p1_transformed[:, 1], c='red', s=100, marker='x', 
#             label='Transformed Points from p1', linewidths=2)

# # 画线连接
# for i in range(num_test_points):
#     plt.plot([p2_test[i, 0], p1_transformed[i, 0]], 
#                 [p2_test[i, 1], p1_transformed[i, 1]], 
#                 color='yellow', linestyle='--', linewidth=1.2)

# plt.legend()
# plt.grid(False)
# plt.axis('on')
# # 保存结果图像
# plt.savefig('Task_2.4_verification_computeH_norm.png', dpi=150, bbox_inches='tight')
# plt.show()

# # 计算每个点的欧氏距离误差
# errors = np.sqrt(np.sum((p2_test - p1_transformed)**2, axis=1))
# avg_error = np.mean(errors)
# print(f"距离误差: {avg_error:.4f}像素")