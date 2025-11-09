import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import cv2

class Visualizer:
    def __init__(self):
        pass
    
    def visualize_3d_reconstruction(self, points_3d, camera_poses, save_path=None):
        # 可视化3D重建结果
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        # 绘制3D点
        if len(points_3d) > 0:
            ax.scatter(points_3d[:, 0], points_3d[:, 1], points_3d[:, 2], 
                      c='b', marker='.', s=1, alpha=0.5, label='3D Points')
        
        # 绘制相机位置和方向
        for i, pose in enumerate(camera_poses):
            if pose is None:
                continue
            
            R = pose[:3, :3]
            t = pose[:3, 3]
            
            # 相机中心
            C = -R.T @ t
            
            # 相机坐标轴
            axes_length = 0.5
            axes = np.eye(3) * axes_length
            axes_world = R.T @ axes
            
            # 绘制相机中心
            ax.scatter(C[0], C[1], C[2], c='r', marker='o', s=50)
            
            # 绘制坐标轴
            colors = ['r', 'g', 'b']
            for j in range(3):
                ax.plot([C[0], C[0] + axes_world[0, j]],
                       [C[1], C[1] + axes_world[1, j]],
                       [C[2], C[2] + axes_world[2, j]], 
                       c=colors[j], linewidth=2)
        
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.legend()
        ax.set_title('3D Reconstruction')
        
        # 设置相同的缩放比例
        max_range = np.array([points_3d[:, 0].max() - points_3d[:, 0].min(),
                             points_3d[:, 1].max() - points_3d[:, 1].min(),
                             points_3d[:, 2].max() - points_3d[:, 2].min()]).max() / 2.0
        
        mid_x = (points_3d[:, 0].max() + points_3d[:, 0].min()) * 0.5
        mid_y = (points_3d[:, 1].max() + points_3d[:, 1].min()) * 0.5
        mid_z = (points_3d[:, 2].max() + points_3d[:, 2].min()) * 0.5
        
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        plt.show()

    def plot_camera_trajectory(self, camera_poses, gt_poses=None, save_path=None):
        # 绘制相机轨迹
        fig = plt.figure(figsize=(15, 5))
        
        # 提取相机中心
        est_centers = []
        for pose in camera_poses:
            if pose is not None:
                R = pose[:3, :3]
                t = pose[:3, 3]
                C = -R.T @ t
                est_centers.append(C)
        est_centers = np.array(est_centers)
        
        # gt相机中心
        if gt_poses is not None:
            gt_centers = []
            for pose in gt_poses:
                if pose.shape[1] == 4:
                    R = pose[:3, :3]
                    t = pose[:3, 3]
                    C = -R.T @ t
                else:
                    C = -pose[:3, :3].T @ pose[:3, 3]
                gt_centers.append(C)
            gt_centers = np.array(gt_centers)
        
        # XY平面
        ax1 = fig.add_subplot(131)
        ax1.plot(est_centers[:, 0], est_centers[:, 1], 'b-o', label='Estimated', markersize=3)
        if gt_poses is not None:
            ax1.plot(gt_centers[:, 0], gt_centers[:, 1], 'r-o', label='Ground Truth', markersize=3)
        ax1.set_xlabel('X')
        ax1.set_ylabel('Y')
        ax1.legend()
        ax1.set_title('Camera Trajectory (XY)')
        ax1.grid(True)
        ax1.axis('equal')
        
        # XZ平面
        ax2 = fig.add_subplot(132)
        ax2.plot(est_centers[:, 0], est_centers[:, 2], 'b-o', label='Estimated', markersize=3)
        if gt_poses is not None:
            ax2.plot(gt_centers[:, 0], gt_centers[:, 2], 'r-o', label='Ground Truth', markersize=3)
        ax2.set_xlabel('X')
        ax2.set_ylabel('Z')
        ax2.legend()
        ax2.set_title('Camera Trajectory (XZ)')
        ax2.grid(True)
        ax2.axis('equal')
        
        # YZ平面
        ax3 = fig.add_subplot(133)
        ax3.plot(est_centers[:, 1], est_centers[:, 2], 'b-o', label='Estimated', markersize=3)
        if gt_poses is not None:
            ax3.plot(gt_centers[:, 1], gt_centers[:, 2], 'r-o', label='Ground Truth', markersize=3)
        ax3.set_xlabel('Y')
        ax3.set_ylabel('Z')
        ax3.legend()
        ax3.set_title('Camera Trajectory (YZ)')
        ax3.grid(True)
        ax3.axis('equal')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        plt.show()