import numpy as np
import cv2

class PoseEstimator:
    def __init__(self):
        pass
    
    def recover_pose_from_essential(self, E, pts1, pts2, K):
        # 使用OpenCV的recoverPose从本质矩阵恢复相机姿态
        # 返回满足cheirality条件的R和t
        _, R, t, mask = cv2.recoverPose(E, pts1, pts2, K)
        return R, t, mask
    
    def recover_pose_manual(self, E, pts1, pts2, K):
        # 手动实现姿态恢复
        # 分解本质矩阵
        U, S, Vt = np.linalg.svd(E)
        
        # 确保det(U) = det(V) = 1
        # print(f"Udet:{np.linalg.det(U)}, Vdet:{np.linalg.det(Vt)}")
        if np.linalg.det(U) < 0:
            U[:, -1] *= -1
        if np.linalg.det(Vt) < 0:
            Vt[-1, :] *= -1
        # W矩阵
        W = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        # 4种可能的解
        R1 = U @ W @ Vt
        R2 = U @ W.T @ Vt
        t1 = U[:, 2]
        t2 = -U[:, 2]
        
        solutions = [(R1, t1), (R1, t2), (R2, t1), (R2, t2)]
        
        # 满足cheirality条件
        best_solution = None
        max_positive_depth = 0
        
        for R, t in solutions:
            # 构建投影矩阵
            P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
            P2 = K @ np.hstack([R, t.reshape(3, 1)])
            
            # 三角化测试点
            positive_count = 0
            test_points = min(50, len(pts1))
            
            for i in range(test_points):
                X = self.triangulate_point(pts1[i], pts2[i], P1, P2)
                
                # 检查深度
                depth1 = X[2]
                depth2 = (R @ X[:3] + t)[2]
                
                if depth1 > 0 and depth2 > 0:
                    positive_count += 1
            
            if positive_count > max_positive_depth:
                max_positive_depth = positive_count
                best_solution = (R, t)
        
        R, t = best_solution
        
        # 创建mask
        mask = np.ones(len(pts1), dtype=np.uint8)
        
        return R, t, mask
    
    def triangulate_point(self, pt1, pt2, P1, P2):
        # 三角化单个点
        A = np.array([
            pt1[0] * P1[2] - P1[0],
            pt1[1] * P1[2] - P1[1],
            pt2[0] * P2[2] - P2[0],
            pt2[1] * P2[2] - P2[1]
        ])
        
        _, _, Vt = np.linalg.svd(A)
        X = Vt[-1]
        X = X / X[3]
        
        return X