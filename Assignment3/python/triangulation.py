import numpy as np
import cv2
from scipy.optimize import least_squares

class Triangulator:
    def __init__(self):
        pass
    
    def triangulate_points(self, pts1, pts2, P1, P2):
        """
        使用OpenCV三角化多个点
        pts1, pts2: 匹配点对 (N, 2)
        P1, P2: 投影矩阵 (3, 4)
        返回: 3D点 (N, 3)
        """
        pts_4d = cv2.triangulatePoints(P1, P2, pts1.T, pts2.T)
        # 转换为非齐次坐标
        pts_3d = pts_4d[:3] / pts_4d[3]
        pts_3d = pts_3d.T
        return pts_3d
    
    def refine_points_nonlinear(self, pts_3d_init, pts1, pts2, P1, P2):
        # 最小化重投影误差实现非线性优化3D点位置
        pts_3d_refined = []
        
        for i in range(len(pts_3d_init)):
            # 为每个点单独优化
            X_init = pts_3d_init[i]
            
            # 定义残差函数
            def residuals(X):
                X_homo = np.append(X, 1)  # 转为齐次坐标
                
                # 投影到图像1
                x1_proj_homo = P1 @ X_homo
                x1_proj = x1_proj_homo[:2] / x1_proj_homo[2]
                error1 = x1_proj - pts1[i]
                
                # 投影到图像2
                x2_proj_homo = P2 @ X_homo
                x2_proj = x2_proj_homo[:2] / x2_proj_homo[2]
                error2 = x2_proj - pts2[i]
                
                # 返回4维残差向量
                return np.concatenate([error1, error2])
            
            # 非线性优化
            result = least_squares(residuals, 
                X_init,
                method='lm',  # Levenberg-Marquardt
                max_nfev=100,  # 最大函数评估次数
                ftol=1e-6,     # 函数值收敛容差
                xtol=1e-6)      # 参数收敛容差
            
            pts_3d_refined.append(result.x)
        
        pts_3d_refined = np.array(pts_3d_refined)
        
        # 计算优化前后的重投影误差
        error_before = self._compute_reprojection_error(pts_3d_init, pts1, pts2, P1, P2)
        error_after = self._compute_reprojection_error(pts_3d_refined, pts1, pts2, P1, P2)
        
        print(f"优化效果：重投影误差{error_before:.4f}→{error_after:.4f}")
        
        return pts_3d_refined
    
    def _compute_reprojection_error(self, pts_3d, pts1, pts2, P1, P2):
        # 计算平均重投影误差
        errors = []
        
        for i in range(len(pts_3d)):
            X_homo = np.append(pts_3d[i], 1)
            
            # 投影到图像1
            x1_proj_homo = P1 @ X_homo
            x1_proj = x1_proj_homo[:2] / x1_proj_homo[2]
            error1 = np.linalg.norm(x1_proj - pts1[i])
            
            # 投影到图像2
            x2_proj_homo = P2 @ X_homo
            x2_proj = x2_proj_homo[:2] / x2_proj_homo[2]
            error2 = np.linalg.norm(x2_proj - pts2[i])
            
            errors.append((error1 + error2) / 2)
        
        return np.mean(errors)
    
    def triangulate_points_manual(self, pts1, pts2, P1, P2, refine=True):
        # 手动使用DLT算法实现三角化
        # 加入非线性优化
        n = len(pts1)
        pts_3d = []
        for i in range(n):

            # DLT算法
            A = np.array([
            pts1[i][0] * P1[2] - P1[0],
            pts1[i][1] * P1[2] - P1[1],
            pts2[i][0] * P2[2] - P2[0],
            pts2[i][1] * P2[2] - P2[1]])
            
            # SVD求解
            _, _, Vt = np.linalg.svd(A)
            X = Vt[-1]
            # 转换为非齐次坐标
            X = X / X[3]
            pts_3d.append(X[:3])

        pts_3d = np.array(pts_3d)
        
        # 非线性优化
        if refine:
            pts_3d_refined = self.refine_points_nonlinear(pts_3d, pts1, pts2, P1, P2)
            return pts_3d_refined
        
        return pts_3d
    
    def filter_points_by_reprojection_error(self, pts_3d, pts1, pts2, P1, P2, threshold=5.0):
        # 根据重投影误差过滤3D点
        valid_indices = []
        
        for i in range(len(pts_3d)):
            X = np.append(pts_3d[i], 1)
            
            # 重投影到图像1
            x1_proj = P1 @ X
            x1_proj = x1_proj[:2] / x1_proj[2]
            error1 = np.linalg.norm(x1_proj - pts1[i])
            
            # 重投影到图像2
            x2_proj = P2 @ X
            x2_proj = x2_proj[:2] / x2_proj[2]
            error2 = np.linalg.norm(x2_proj - pts2[i])
            
            # 检查误差和深度
            if error1 < threshold and error2 < threshold:
                depth1 = (P1 @ X)[2]
                depth2 = (P2 @ X)[2]
                if depth1 > 0 and depth2 > 0:
                    valid_indices.append(i)
        
        return valid_indices
