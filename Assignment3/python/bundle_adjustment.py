import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

class BundleAdjustment:
    def __init__(self):
        pass
    
    def mat_rot_rvec(self, rvec):
        # 旋转向量转旋转矩阵
        theta = np.linalg.norm(rvec)
        if theta < 1e-10:
            return np.eye(3)
        
        r = rvec / theta
        K = np.array([
            [0, -r[2], r[1]],
            [r[2], 0, -r[0]],
            [-r[1], r[0], 0]
        ])
        
        R = np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)
        return R
    
    def bundle_adjustment_sparsity(self, n_cameras, n_points, camera_indices, point_indices):
        # 构建雅可比矩阵的稀疏结构
        m = len(camera_indices) * 2
        n = n_cameras * 6 + n_points * 3
        A = lil_matrix((m, n), dtype=int)
        
        i = np.arange(len(camera_indices))
        for s in range(6):
            A[2 * i, camera_indices * 6 + s] = 1
            A[2 * i + 1, camera_indices * 6 + s] = 1
        
        for s in range(3):
            A[2 * i, n_cameras * 6 + point_indices * 3 + s] = 1
            A[2 * i + 1, n_cameras * 6 + point_indices * 3 + s] = 1
        
        return A

    def bundle_adjustment(self, points_3d, camera_params, points_2d, camera_indices, point_indices, K):
        """
        光束法平差优化
        points_3d: 3D点 (N, 3)
        camera_params: 相机参数 (M, 6)
        points_2d: 观测到的2D点
        camera_indices: 每个2D点对应的相机索引
        point_indices: 每个2D点对应的3D点索引
        K: 相机内参
        """
        n_cameras = camera_params.shape[0]
        n_points = points_3d.shape[0]
        
        # 初始参数
        x0 = np.hstack([camera_params.ravel(), points_3d.ravel()])
        
        # 优化
        res = least_squares(
            self.reprojection_error,
            x0,
            jac_sparsity=self.bundle_adjustment_sparsity(n_cameras, n_points, camera_indices, point_indices),
            verbose=2,
            x_scale='jac',
            ftol=1e-4,
            method='trf',
            args=(n_cameras, n_points, camera_indices, point_indices, points_2d, K)
        )
        
        # 提取优化后的参数
        camera_params_opt = res.x[:n_cameras * 6].reshape(n_cameras, 6)
        points_3d_opt = res.x[n_cameras * 6:].reshape(n_points, 3)
        
        return camera_params_opt, points_3d_opt
    
    def reprojection_error(self, params, n_cameras, n_points, camera_indices, point_indices, points_2d, K):
        # 计算重投影误差
        camera_params = params[:n_cameras * 6].reshape(n_cameras, 6)
        points_3d = params[n_cameras * 6:].reshape(n_points, 3)
        
        errors = []
        
        for i in range(len(points_2d)):
            cam_idx = camera_indices[i]
            pt_idx = point_indices[i]
            
            # 相机参数
            rvec = camera_params[cam_idx, :3]
            tvec = camera_params[cam_idx, 3:]
            
            # 旋转矩阵
            R = self.mat_rot_rvec(rvec)
            
            # 投影
            X = points_3d[pt_idx]
            x_cam = R @ X + tvec
            x_proj = K @ x_cam
            x_proj = x_proj[:2] / x_proj[2]
            
            # 误差
            error = x_proj - points_2d[i]
            errors.extend(error)
        
        return np.array(errors)