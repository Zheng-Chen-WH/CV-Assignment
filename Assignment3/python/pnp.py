import numpy as np
import cv2
from scipy.optimize import least_squares

class PnPSolver:
    def __init__(self, method='iterative'):
        # 初始化PnP求解器
        self.method = method
    
    def solve_pnp(self, pts_3d, pts_2d, K):
        #cv2库求解PnP问题
        # 选择方法
        if self.method == 'iterative':
            method = cv2.SOLVEPNP_ITERATIVE
        elif self.method == 'p3p':
            method = cv2.SOLVEPNP_P3P
        elif self.method == 'epnp':
            method = cv2.SOLVEPNP_EPNP
        else:
            method = cv2.SOLVEPNP_DLS
        
        # 使用RANSAC提高鲁棒性
        dist_coeffs = np.zeros(4)
        success, rvec, tvec, inliers = cv2.solvePnPRansac(
            pts_3d, pts_2d, K, dist_coeffs,
            iterationsCount=1000,
            reprojectionError=8.0,
            confidence=0.99,
            flags=method
        )
        
        if not success:
            return None, None, None
        
        # 转换旋转向量为旋转矩阵
        R, _ = cv2.Rodrigues(rvec)
        t = tvec.flatten()
        
        return R, t, inliers
    
    def normalize_points(self, points_2d, K):
        # 将像素坐标转换为归一化坐标
        points_homo = np.hstack([points_2d, np.ones((len(points_2d), 1))])
        points_normalized = (np.linalg.inv(K) @ points_homo.T).T
        return points_normalized[:, :2]
    
    def solve_pnp_dlt(self, points_3d, points_2d_normalized):
        # 使用DLT算法求解PnP
        n = len(points_3d)
        if n < 6:
            return None, None
        
        # 构建DLT矩阵
        A = []
        for i in range(n):
            X, Y, Z = points_3d[i]
            u, v = points_2d_normalized[i]
            
            A.append([X, Y, Z, 1, 0, 0, 0, 0, -u*X, -u*Y, -u*Z, -u])
            A.append([0, 0, 0, 0, X, Y, Z, 1, -v*X, -v*Y, -v*Z, -v])
        
        A = np.array(A)
        
        # SVD求解
        _, _, Vt = np.linalg.svd(A)
        P = Vt[-1].reshape(3, 4)
        
        # 提取R和t
        R_approx = P[:, :3]
        t = P[:, 3]
        
        # 使用SVD正交化R
        U, _, Vt = np.linalg.svd(R_approx)
        R = U @ Vt
        
        # 确保det(R) = 1
        if np.linalg.det(R) < 0:
            R = -R
            t = -t
        
        #调整t的尺度
        scale = np.linalg.norm(R_approx) / np.linalg.norm(R)
        t = t / scale
        
        return R, t
    
    def compute_inliers(self, points_3d, points_2d_normalized, R, t, threshold):
        # 计算内点
        inliers = []
        
        for i in range(len(points_3d)):
            # 投影3D点
            X = points_3d[i]
            x_proj = R @ X + t
            
            # 转换为归一化图像坐标
            if x_proj[2] <= 0:
                continue
            
            x_proj = x_proj[:2] / x_proj[2]
            
            # 计算重投影误差
            error = np.linalg.norm(x_proj - points_2d_normalized[i])
            
            if error < threshold:
                inliers.append(i)
        
        return inliers
    
    def refine_pose_nonlinear(self, R_init, t_init, points_3d, points_2d_normalized):
        # 最小化重投影误差优化相机位姿
        # 将R转换为旋转向量
        rvec_init, _ = cv2.Rodrigues(R_init)
        rvec_init = rvec_init.flatten()
        params_init = np.concatenate([rvec_init, t_init.flatten()])
        
        # 定义残差函数
        def residuals(params):
            # 计算重投影误差残差
            rvec = params[:3]
            t = params[3:6]
            
            # 旋转向量转旋转矩阵
            R, _ = cv2.Rodrigues(rvec)
            
            errors = []
            for i in range(len(points_3d)):
                # 投影3D点
                X = points_3d[i]
                x_proj = R @ X + t
                # 深度
                if x_proj[2] <= 0:
                    errors.extend([100.0, 100.0])  # 惩罚负深度
                    continue
                # 归一化坐标
                x_proj_norm = x_proj[:2] / x_proj[2]
                # 重投影误差
                error = x_proj_norm - points_2d_normalized[i]
                errors.extend(error)
            return np.array(errors)
        
        # 优化
        result = least_squares(residuals, params_init, method='lm',  # Levenberg-Marquardt
            max_nfev=200,
            ftol=1e-6,
            xtol=1e-6)
        
        # 提取优化后的参数
        rvec_refined = result.x[:3]
        t_refined = result.x[3:6]
        
        # 转换回旋转矩阵
        R_refined, _ = cv2.Rodrigues(rvec_refined)
        
        return R_refined, t_refined
    
    def solve_pnp_manual(self, points_3d, points_2d, K, refine=True):
        # 使用DLT + RANSAC手动实现PnP求解
        if len(points_3d) < 6:
            return None, None, None
        
        # 归一化2D点
        points_2d_normalized = self.normalize_points(points_2d, K)
        best_inliers = []
        max_inliers = 0
        n_iterations = 1000
        threshold = 8.0 / max(K[0, 0], K[1, 1])  # 归一化坐标下的阈值
        
        for _ in range(n_iterations):
            # 随机选择6个点
            if len(points_3d) < 6:
                break
            indices = np.random.choice(len(points_3d), 6, replace=False)
            sample_3d = points_3d[indices]
            sample_2d = points_2d_normalized[indices]
            
            # DLT求解
            R, t = self.solve_pnp_dlt(sample_3d, sample_2d)
            if R is None:
                continue
            
            # 计算内点
            inliers = self.compute_inliers(points_3d, points_2d_normalized, R, t, threshold)
            if len(inliers) > max_inliers:
                max_inliers = len(inliers)
                best_inliers = inliers
        
        if len(best_inliers) < 6:
            return None, None, None
        # 使用所有内点重新估计
        inlier_3d = points_3d[best_inliers]
        inlier_2d = points_2d_normalized[best_inliers]
        R, t = self.solve_pnp_dlt(inlier_3d, inlier_2d)
        
        # 非线性优化
        if refine and R is not None:
            R, t = self.refine_pose_nonlinear(R, t, inlier_3d, inlier_2d)
        
        return R, t, np.array(best_inliers).reshape(-1, 1)