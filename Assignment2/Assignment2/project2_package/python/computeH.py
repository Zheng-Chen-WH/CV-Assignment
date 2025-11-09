# Q2.3

import numpy as np
import cv2 
from matchPics import matchPics
import matplotlib.pyplot as plt

def computeH(x1, x2):
    """
    计算H矩阵，将x2中的点映射到X1中.

    Args:
        p1: N*2数组，P1中的N个点坐标，转换目标点.
        p2: N*2数组，P2中的N个点坐标，转换来源点.

    Returns:
        3*3矩阵.
    """
    num_points = x1.shape[0]

    A = []
    for i in range(num_points):
        x_to, y_to = x1[i]  # 图1中点的坐标
        x_from, y_from = x2[i]    # 图2中点的坐标
        
        # x' = (h11*x + h12*y + h13) / (h31*x + h32*y + h33)
        # y' = (h21*x + h22*y + h23) / (h31*x + h32*y + h33)
        row1 = [-x_from, -y_from, -1,  0,   0,  0, x_to * x_from, x_to * y_from, x_to]
        row2 = [  0,   0,  0, -x_from, -y_from, -1, y_to * x_from, y_to * y_from, y_to]
        
        A.append(row1)
        A.append(row2)
    
    # print(A)
    A = np.array(A)

    # SVD求解
    U, S, Vt = np.linalg.svd(A)
    
    # 特征向量
    h = Vt[-1]
    H2to1 = h.reshape((3, 3))
    
    # 归一化H
    H2to1 = H2to1 / H2to1[2, 2]
    
    return H2to1

'''需要验证时取消注释'''
# img_from = cv2.imread('data/cv_cover.jpg')
# img_to = cv2.imread('data/cv_desk.png')

# # SIFT匹配
# locs1, locs2, _, _, _, _ = matchPics(img_from, img_to, method='SIFT')

# # computeH
# H2to1 = computeH(locs1, locs2)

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
# plt.savefig('Task_2.3_verification_computeH.png', dpi=150, bbox_inches='tight')
# plt.show()

# # 计算每个点的欧氏距离误差
# errors = np.sqrt(np.sum((p2_test - p1_transformed)**2, axis=1))
# avg_error = np.mean(errors)
# print(f"距离误差: {avg_error:.4f}像素")