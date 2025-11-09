import numpy as np
import cv2

class EssentialMatrixEstimator:
    def __init__(self, method='ransac', threshold=0.5, confidence=0.999):
        # RANSAC
        self.method = method
        self.threshold = threshold
        self.confidence = confidence

    def estimate_essential_matrix(self, pts1, pts2, K):
        # 用cv2估计本质矩阵
        if len(pts1) < 8: # 点过少
            print("点过少，跳过ransac")
            return None, np.zeros(len(pts1), dtype=np.uint8)
        
        if self.method == 'ransac':
            E, mask = cv2.findEssentialMat(
                pts1, pts2, K,
                method=cv2.RANSAC,
                prob=self.confidence,
                threshold=self.threshold)
        else:
            E, mask = cv2.findEssentialMat(
                pts1, pts2, K,
                method=cv2.LMEDS)
        
        # print(E, mask)
        if E is None:
            return None, np.zeros(len(pts1), dtype=np.uint8)
        
        return E, mask
    
    
    def normalize_points(self, pts, K):
        # 将像素坐标转换为归一化坐标
        pts_homogeneous = np.hstack([pts, np.ones((len(pts), 1))])
        pts_normalized = (np.linalg.inv(K) @ pts_homogeneous.T).T
        return pts_normalized[:, :2]
    "————————————————————————————————————————————————————————————————————————————————————————————————————"
    def eight_point_algorithm(self, pts1, pts2):
        # 8点法计算本质矩阵
        n = len(pts1)
        if n < 8:
            return None
        
        A = np.zeros((n, 9))
        for i in range(n):
            x1, y1 = pts1[i]
            x2, y2 = pts2[i]
            A[i] = [x2*x1, x2*y1, x2, y2*x1, y2*y1, y2, x1, y1, 1]
        
        _, _, Vt = np.linalg.svd(A)
        E = Vt[-1].reshape(3, 3)
        
        # 强制Essential Matrix约束
        U, S, Vt = np.linalg.svd(E)
        S = np.array([1, 1, 0]) # 参考CV2的函数
        # S = np.array([(S[0] + S[1]) / 2.0, (S[0] + S[1]) / 2.0, 0.0]) 
        E = U @ np.diag(S) @ Vt
        
        return E
    
    def compute_inliers(self, pts1, pts2, E, threshold):
        # 计算满足本质矩阵约束的内点
        inliers = []
        
        for i in range(len(pts1)):
            x1 = np.array([pts1[i][0], pts1[i][1], 1])
            x2 = np.array([pts2[i][0], pts2[i][1], 1])
            
            error = np.abs(x2.T @ E @ x1)
            
            if error < threshold:
                inliers.append(i)
        
        return inliers
    
    def estimate_essential_matrix_manual(self, pts1, pts2, K):
        """手动实现本质矩阵估计"""
        pts1_norm = self.normalize_points(pts1, K)
        pts2_norm = self.normalize_points(pts2, K)
        best_E = None
        best_inliers = []
        max_inliers = 0
        n_iterations = 2000
        
        for _ in range(n_iterations):
            if len(pts1_norm) < 8:
                break
            
            indices = np.random.choice(len(pts1_norm), 8, replace=False)
            sample_pts1 = pts1_norm[indices]
            sample_pts2 = pts2_norm[indices]
    
            E = self.eight_point_algorithm(sample_pts1, sample_pts2)
            if E is None:
                continue
            inliers = self.compute_inliers(pts1_norm, pts2_norm, E, self.threshold / max(K[0,0], K[1,1]))
            
            if len(inliers) > max_inliers:
                max_inliers = len(inliers)
                best_E = E
                best_inliers = inliers
        
        if len(best_inliers) >= 8:
            inlier_pts1 = pts1_norm[best_inliers]
            inlier_pts2 = pts2_norm[best_inliers]
            best_E = self.eight_point_algorithm(inlier_pts1, inlier_pts2)
        
        mask = np.zeros(len(pts1), dtype=np.uint8)
        if len(best_inliers) > 0:
            mask[best_inliers] = 1
        
        return best_E, mask
    "—————————————————————————————————————————————————以下为ai号称根据cv2改进的算法———————————————————————————————————————————————————"
    # def compute_normalization_transform(self, pts):
    #     # Hartley归一化变换
    #     centroid = np.mean(pts, axis=0)
    #     dist = np.linalg.norm(pts - centroid, axis=1)
    #     avg_dist = np.mean(dist)
        
    #     if avg_dist < 1e-10:
    #         return np.eye(3)
    #     scale = np.sqrt(2.0) / avg_dist
    #     T = np.array([[scale, 0, -scale * centroid[0]],
    #         [0, scale, -scale * centroid[1]],
    #         [0, 0, 1]])
    #     return T
    
    # def eight_point_algorithm(self, pts1, pts2):
    #     # 修正后的8点法
    #     assert len(pts1) >= 8
        
    #     # Hartley归一化
    #     T1 = self.compute_normalization_transform(pts1)
    #     T2 = self.compute_normalization_transform(pts2)
        
    #     pts1_h = np.hstack([pts1, np.ones((len(pts1), 1))])
    #     pts2_h = np.hstack([pts2, np.ones((len(pts2), 1))])
    #     pts1_n = (T1 @ pts1_h.T).T
    #     pts2_n = (T2 @ pts2_h.T).T
        
    #     # 构建系数矩阵
    #     A = np.zeros((len(pts1), 9))
    #     for i in range(len(pts1)):
    #         x1, y1, _ = pts1_n[i]
    #         x2, y2, _ = pts2_n[i]
    #         A[i] = [x2*x1, x2*y1, x2, y2*x1, y2*y1, y2, x1, y1, 1]
        
    #     # SVD求解
    #     _, _, Vt = np.linalg.svd(A)
    #     E_n = Vt[-1].reshape(3, 3)
        
    #     # 强制秩2约束
    #     U, S, Vt = np.linalg.svd(E_n)
    #     # 理论奇异值必须为[1,1,0]
    #     # S_new = np.array([1.0, 1.0, 0.0])
    #     S[-1] = 0
    #     E_n = U @ np.diag(S) @ Vt
        
    #     # 反归一化
    #     E = T2.T @ E_n @ T1

    #     return E

    # def sampson_error(self, pts1, pts2, E):
    #     # Sampson几何误差
    #     errors = []
    #     for i in range(len(pts1)):
    #         x1 = np.array([pts1[i][0], pts1[i][1], 1.0])
    #         x2 = np.array([pts2[i][0], pts2[i][1], 1.0])
            
    #         Ex1 = E @ x1
    #         Etx2 = E.T @ x2
    #         x2tEx1 = x2.T @ Ex1
            
    #         denominator = Ex1[0]**2 + Ex1[1]**2 + Etx2[0]**2 + Etx2[1]**2
    #         if denominator < 1e-10:
    #             errors.append(1e6)
    #             continue
            
    #         error = (x2tEx1**2) / denominator  # Sampson误差平方
    #         errors.append(np.sqrt(np.abs(error)))
        
    #     return np.array(errors)

    # def compute_inliers(self, pts1, pts2, E):
    #     # 基于Sampson误差的内点判定
    #     errors = self.sampson_error(pts1, pts2, E)
    #     inliers = np.where(errors < self.threshold)[0]
    #     return inliers, errors

    # def estimate_essential_matrix_manual(self, pts1, pts2, K):
    #     # 手动实现，参考CV2
    #     pts1_norm = self.normalize_points(pts1, K)
    #     pts2_norm = self.normalize_points(pts2, K)
        
    #     best_E = None
    #     best_inliers = []
    #     max_inliers = 0

    #     # 自适应迭代次数
    #     outlier_ratio = 0.5
    #     max_iters = int(np.log(1-self.confidence) / np.log(1-(1-outlier_ratio)**8))
    #     max_iters = min(max_iters, 10000)

    #     for _ in range(max_iters):
    #         if len(pts1_norm) < 8:
    #             break
    #         # RANSAC采样
    #         indices = np.random.choice(len(pts1_norm), 8, replace=False)
    #         sample_pts1 = pts1_norm[indices]
    #         sample_pts2 = pts2_norm[indices]
    #         # 计算本质矩阵
    #         E = self.eight_point_algorithm(sample_pts1, sample_pts2)
    #         # 内点检验
    #         inliers, _ = self.compute_inliers(pts1_norm, pts2_norm, E)
    #         if len(inliers) > max_inliers:
    #             max_inliers = len(inliers)
    #             best_E = E
    #             best_inliers = inliers

    #             # 动态更新迭代次数
    #             outlier_ratio = 1 - len(inliers) / len(pts1_norm)
    #             max_iters = int(np.log(1-self.confidence) / np.log(1-(1-outlier_ratio)**8))

    #     if len(best_inliers) >= 8:
    #         inlier_pts1 = pts1_norm[best_inliers]
    #         inlier_pts2 = pts2_norm[best_inliers]
    #         best_E = self.eight_point_algorithm(inlier_pts1, inlier_pts2)

    #     # 生成mask
    #     mask = np.zeros(len(pts1), dtype=np.uint8)
    #     if len(best_inliers) > 0:
    #         mask[best_inliers] = 1
        
    #     return best_E, mask