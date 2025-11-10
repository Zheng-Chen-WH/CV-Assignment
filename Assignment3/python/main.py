import numpy as np
import cv2
import os
from pathlib import Path

from feature_matching import FeatureMatcher
from essential_matrix import EssentialMatrixEstimator
from pose_estimation import PoseEstimator
from triangulation import Triangulator
from pnp import PnPSolver
from bundle_adjustment import BundleAdjustment
from visualization import Visualizer
from utils import *

class SfMPipeline:
    def __init__(self, data_path, use_manual=False, downsample=8):
        self.data_path = data_path
        self.use_manual = use_manual
        self.downsample = downsample
        
        # 检测数据集类型
        self.dataset_type = detect_dataset_type(data_path)
        
        # 加载数据
        self.images = load_images(data_path, downsample=downsample)
        self.K = load_camera_param(data_path, downsample=downsample)
        self.gt_poses = None
        if self.dataset_type == 'llff':
            self.gt_poses = load_ground_truth_poses(data_path)
        # print(f"Loaded {len(self.images)} images")
        # print(f"图片尺寸:{self.images[0].shape[:2]}")
        # print(f"K:{self.K}")
        # 初始化模块
        self.feature_matcher = FeatureMatcher(method='sift', ratio_threshold=0.7)  # sift/orb
        self.essential_estimator = EssentialMatrixEstimator(method='ransac', threshold=0.5, confidence=0.999)  # 默认RANSAC
        self.pose_estimator = PoseEstimator()
        self.triangulator = Triangulator()
        self.pnp_solver = PnPSolver(method='iterative') # 'iterative'/'p3p'/'epnp'/'dls'
        self.bundle_adjuster = BundleAdjustment()
        self.visualizer = Visualizer()
        # 存储重建结果
        self.camera_poses = [None] * len(self.images)
        self.points_3d = np.array([]).reshape(0, 3)
        self.point_colors = np.array([]).reshape(0, 3)
        self.point_to_2d = {}
        self.point_to_color = {}

    def find_best_initialization_pair(self, num_pairs_to_test=10):
        # 寻找最佳的初始化图像对
        # 标准：特征匹配数量多、baseline足够大、内点比例高
        best_score = 0
        best_pair = (0, 1)
        # 测试不同的图像对
        test_pairs = []
        # 测试间隔较大的图像对（更大的baseline）
        for gap in [3, 5, 8, 10, 12, 15]:
            if gap < len(self.images):
                test_pairs.append((0, gap))
        # 测试中间的图像对
        mid = len(self.images) // 2
        for gap in [5, 8, 10, 12, 15]:
            if mid + gap < len(self.images):
                test_pairs.append((mid, mid + gap))
        for idx1, idx2 in test_pairs[:num_pairs_to_test]:
            img1 = self.images[idx1]
            img2 = self.images[idx2]
            # 特征匹配
            pts1, pts2, _, _, matches = self.feature_matcher.match_image_pair(img1, img2)
            if len(matches) < 100:
                continue
            # 估计本质矩阵
            if self.use_manual: # 手动函数
                E, mask = self.essential_estimator.estimate_essential_matrix(pts1, pts2, self.K)
                # print(f"CV2 E:{E}")
                # E, mask = self.essential_estimator.estimate_essential_matrix_manual(pts1, pts2, self.K)
                # print(f"manual E:{E}")
                # print("——————————————")
            else: # cv2
                E, mask = self.essential_estimator.estimate_essential_matrix(pts1, pts2, self.K)
            if E is None:
                continue
            inlier_ratio = np.sum(mask) / len(mask)
            num_inliers = np.sum(mask)
            # 分数 = 内点数量 * 内点比例
            score = num_inliers * inlier_ratio
            if score > best_score:
                best_score = score
                best_pair = (idx1, idx2)
        return best_pair
    
    def initialize_reconstruction(self, idx1=0, idx2=1):
        #初始化重建
        img1, img2 = self.images[idx1], self.images[idx2]
        #特征匹配
        pts1, pts2, kp1, kp2, matches = self.feature_matcher.match_image_pair(img1, img2)
        #估计本质矩阵
        if self.use_manual: # 手动函数
            E, mask = self.essential_estimator.estimate_essential_matrix(pts1, pts2, self.K)
            # print(f"CV2 E:{E}")
            # E, mask = self.essential_estimator.estimate_essential_matrix_manual(pts1, pts2, self.K)
            # print(f"manual E:{E}")
            # print("——————————————")
        else: # cv2
            E, mask = self.essential_estimator.estimate_essential_matrix(pts1, pts2, self.K)
        pts1 = pts1[mask.ravel() == 1]
        pts2 = pts2[mask.ravel() == 1]
        # 恢复相机姿态
        if self.use_manual:
            R, t, mask = self.pose_estimator.recover_pose_manual(E, pts1, pts2, self.K)
        else:
            R, t, mask = self.pose_estimator.recover_pose_from_essential(E, pts1, pts2, self.K)
        # 设置第一个相机为世界坐标系原点
        self.camera_poses[idx1] = np.hstack([np.eye(3), np.zeros((3, 1))])
        self.camera_poses[idx2] = np.hstack([R, t.reshape(3, 1)])
        # 三角化
        P1 = self.K @ self.camera_poses[idx1]
        P2 = self.K @ self.camera_poses[idx2]
        if self.use_manual:
            pts_3d = self.triangulator.triangulate_points_manual(pts1, pts2, P1, P2, refine=True) # refine启用非线性优化
        else:
            pts_3d = self.triangulator.triangulate_points(pts1, pts2, P1, P2)
        # 过滤无效点
        valid_indices = self.triangulator.filter_points_by_reprojection_error(
            pts_3d, pts1, pts2, P1, P2, threshold=3.0
        )
        
        # 移除距离相机太近或太远的点
        valid_indices_depth = []
        for idx in valid_indices:
            X = pts_3d[idx]
            # 检查深度
            depth1 = (self.camera_poses[idx1][:3, :3] @ X + self.camera_poses[idx1][:3, 3])[2]
            depth2 = (self.camera_poses[idx2][:3, :3] @ X + self.camera_poses[idx2][:3, 3])[2]
            
            # 计算点到相机的距离
            C1 = -self.camera_poses[idx1][:3, :3].T @ self.camera_poses[idx1][:3, 3]
            C2 = -self.camera_poses[idx2][:3, :3].T @ self.camera_poses[idx2][:3, 3]
            dist1 = np.linalg.norm(X - C1)
            dist2 = np.linalg.norm(X - C2)
            
            # 合理的深度范围
            if depth1 > 0.1 and depth2 > 0.1 and dist1 < 100 and dist2 < 100:
                valid_indices_depth.append(idx)
        
        valid_indices = valid_indices_depth
        pts_3d = pts_3d[valid_indices]
        pts1 = pts1[valid_indices]
        pts2 = pts2[valid_indices]
        self.points_3d = pts_3d
        print(f"三角化3D点：{len(pts_3d)}")
        
        # 存储2D-3D对应关系和颜色
        for i, pt_3d in enumerate(pts_3d):
            pt_idx = len(self.point_to_2d)
            self.point_to_2d[pt_idx] = {idx1: pts1[i],
                                        idx2: pts2[i]}
            
            # 提取颜色
            color1 = img1[int(pts1[i][1]), int(pts1[i][0])]
            color2 = img2[int(pts2[i][1]), int(pts2[i][0])]
            avg_color = (color1.astype(float) + color2.astype(float)) / 2
            self.point_to_color[pt_idx] = avg_color
        
        # 计算初始化的中位数深度作为归一化尺度
        depths = []
        for idx in [idx1, idx2]:
            for pt_3d in pts_3d:
                depth = (self.camera_poses[idx][:3, :3] @ pt_3d + self.camera_poses[idx][:3, 3])[2]
                depths.append(depth)
        median_depth = np.median(depths)
        # 让中位数深度为10
        scale_factor = 10.0 / median_depth
        self.points_3d *= scale_factor
        self.camera_poses[idx2][:3, 3] *= scale_factor
        print(f"归一化尺度：{scale_factor:.3f}")
    
    def find_next_best_camera(self, unregistered_cameras):
        # 注册下一个最佳相机
        best_camera = None
        best_score = 0
        registered_cameras = [i for i, pose in enumerate(self.camera_poses) if pose is not None]
        for cam_idx in unregistered_cameras:
            score = 0
            # 与已注册相机匹配
            for reg_cam_idx in registered_cameras[-5:]:
                img1 = self.images[reg_cam_idx]
                img2 = self.images[cam_idx]  
                pts1, pts2, _, _, matches = self.feature_matcher.match_image_pair(img1, img2)
                # 计算有多少匹配点对应已有的3D点
                num_3d_matches = 0
                for pt_idx, observations in self.point_to_2d.items():
                    if reg_cam_idx in observations:
                        num_3d_matches += 1
                score += len(matches) + num_3d_matches * 2
            if score > best_score:
                best_score = score
                best_camera = cam_idx
        return best_camera
    
    def local_bundle_adjustment(self, camera_indices):
        # 局部Bundle Adjustment
        if len(camera_indices) < 2:
            return
        # 收集相机和点
        camera_indices_local = []
        point_indices_local = []
        points_2d_local = []
        local_camera_map = {}
        local_point_map = {}
        
        for cam_idx in camera_indices:
            if self.camera_poses[cam_idx] is None:
                continue
            local_cam_idx = len(local_camera_map)
            local_camera_map[cam_idx] = local_cam_idx
        for pt_idx, observations in self.point_to_2d.items():
            for cam_idx in camera_indices:
                if cam_idx in observations and cam_idx in local_camera_map:
                    if pt_idx not in local_point_map:
                        local_point_map[pt_idx] = len(local_point_map)
                    
                    camera_indices_local.append(local_camera_map[cam_idx])
                    point_indices_local.append(local_point_map[pt_idx])
                    points_2d_local.append(observations[cam_idx])

        if len(points_2d_local) < 10:
            return
        # 准备参数
        camera_params = []
        for cam_idx in camera_indices:
            if self.camera_poses[cam_idx] is None:
                continue
            R = self.camera_poses[cam_idx][:3, :3]
            t = self.camera_poses[cam_idx][:3, 3]
            rvec, _ = cv2.Rodrigues(R)
            camera_params.append(np.concatenate([rvec.flatten(), t]))
        
        camera_params = np.array(camera_params)
        points_3d_local = []
        for pt_idx in sorted(local_point_map.keys()):
            points_3d_local.append(self.points_3d[pt_idx])
        points_3d_local = np.array(points_3d_local)

        camera_params_opt, points_3d_opt = self.bundle_adjuster.bundle_adjustment(points_3d_local,
            camera_params, np.array(points_2d_local), np.array(camera_indices_local), np.array(point_indices_local), self.K)
        
        # 更新参数
        cam_counter = 0
        for cam_idx in camera_indices:
            if self.camera_poses[cam_idx] is None:
                continue
            rvec = camera_params_opt[cam_counter, :3]
            tvec = camera_params_opt[cam_counter, 3:]
            R, _ = cv2.Rodrigues(rvec)
            self.camera_poses[cam_idx] = np.hstack([R, tvec.reshape(3, 1)])
            cam_counter += 1
        
        for pt_idx, local_idx in local_point_map.items():
            self.points_3d[pt_idx] = points_3d_opt[local_idx]
    
    def global_bundle_adjustment(self):
        # 全局
        camera_indices_all = []
        point_indices_all = []
        points_2d_all = []
        camera_map = {}
        point_map = {}
        
        for cam_idx, pose in enumerate(self.camera_poses):
            if pose is None:
                continue
            camera_map[cam_idx] = len(camera_map)
        
        for pt_idx in self.point_to_2d.keys():
            point_map[pt_idx] = len(point_map)
        
        for pt_idx, observations in self.point_to_2d.items():
            for cam_idx, pt_2d in observations.items():
                if cam_idx in camera_map:
                    camera_indices_all.append(camera_map[cam_idx])
                    point_indices_all.append(point_map[pt_idx])
                    points_2d_all.append(pt_2d)
        
        if len(points_2d_all) < 10:
            return
        
        camera_params = []
        for cam_idx, pose in enumerate(self.camera_poses):
            if pose is None:
                continue
            R = pose[:3, :3]
            t = pose[:3, 3]
            rvec, _ = cv2.Rodrigues(R)
            camera_params.append(np.concatenate([rvec.flatten(), t]))
        
        camera_params = np.array(camera_params)
        
        points_3d_ordered = []
        for pt_idx in sorted(point_map.keys()):
            points_3d_ordered.append(self.points_3d[pt_idx])
        points_3d_ordered = np.array(points_3d_ordered)
        camera_params_opt, points_3d_opt = self.bundle_adjuster.bundle_adjustment(points_3d_ordered,camera_params, np.array(points_2d_all), 
                                                                                  np.array(camera_indices_all), np.array(point_indices_all), self.K)
        cam_counter = 0
        for cam_idx, pose in enumerate(self.camera_poses):
            if pose is None:
                continue
            rvec = camera_params_opt[cam_counter, :3]
            tvec = camera_params_opt[cam_counter, 3:]
            R, _ = cv2.Rodrigues(rvec)
            self.camera_poses[cam_idx] = np.hstack([R, tvec.reshape(3, 1)])
            cam_counter += 1
        
        for pt_idx, local_idx in point_map.items():
            self.points_3d[pt_idx] = points_3d_opt[local_idx]
    
    def reconstruction(self):
        # 增量重建
        registered_cameras = [i for i, pose in enumerate(self.camera_poses) if pose is not None]
        unregistered_cameras = [i for i in range(len(self.images)) if i not in registered_cameras]
        while len(unregistered_cameras) > 0:
            # 找到下一个最佳相机
            next_camera = self.find_next_best_camera(unregistered_cameras)
            if next_camera is None:
                break
            img_idx = next_camera
            # 找到2D-3D对应关系
            matches_2d = []
            matches_3d = []
            matches_pt_idx = []
            # 与所有已注册的相机匹配
            for reg_cam_idx in registered_cameras[-3:]:  # 与最近的3个相机匹配
                img_curr = self.images[img_idx]
                img_reg = self.images[reg_cam_idx]
                pts_reg, pts_curr, _, _, matches = self.feature_matcher.match_image_pair(img_reg, img_curr)
                # 找到已有3D点的对应关系
                for pt_idx, observations in self.point_to_2d.items():
                    if reg_cam_idx in observations:
                        pt_2d_reg = observations[reg_cam_idx]
                        # 在匹配中查找
                        for i in range(len(pts_reg)):
                            if np.linalg.norm(pts_reg[i] - pt_2d_reg) < 2.0:
                                matches_2d.append(pts_curr[i])
                                matches_3d.append(self.points_3d[pt_idx])
                                matches_pt_idx.append(pt_idx)
                                break
            if len(matches_3d) < 10:
                unregistered_cameras.remove(img_idx)
                continue
            matches_2d = np.array(matches_2d)
            matches_3d = np.array(matches_3d)
            # PnP求解相机姿态
            if self.use_manual:
                # R, t, inliers = self.pnp_solver.solve_pnp(matches_3d, matches_2d, self.K)
                # print(f"CV2: R:{R},t:{t}")
                R, t, inliers = self.pnp_solver.solve_pnp_manual(matches_3d, matches_2d, self.K, refine=True)
                # print(f"manual: R:{R},t:{t}")
                # print("————————————")
            else:
                R, t, inliers = self.pnp_solver.solve_pnp(matches_3d, matches_2d, self.K)
            if R is None or (inliers is not None and len(inliers) < 10):
                print(f"PnP内点过少")
                unregistered_cameras.remove(img_idx)
                continue
            self.camera_poses[img_idx] = np.hstack([R, t.reshape(3, 1)])
            # 更新观测
            if inliers is not None:
                for inlier_idx in inliers.flatten():
                    pt_idx = matches_pt_idx[inlier_idx]
                    self.point_to_2d[pt_idx][img_idx] = matches_2d[inlier_idx]
            # 三角化新点
            new_points_added = 0
            for reg_cam_idx in registered_cameras[-3:]:
                img_curr = self.images[img_idx]
                img_reg = self.images[reg_cam_idx]
                pts_reg, pts_curr, _, _, matches = self.feature_matcher.match_image_pair(img_reg, img_curr)
                if len(matches) < 20:
                    continue
                P_reg = self.K @ self.camera_poses[reg_cam_idx]
                P_curr = self.K @ self.camera_poses[img_idx]
                if self.use_manual:
                    new_pts_3d = self.triangulator.triangulate_points_manual(pts_reg, pts_curr, P_reg, P_curr, refine=True) # refine启用非线性优化
                else:
                    new_pts_3d = self.triangulator.triangulate_points(pts_reg, pts_curr, P_reg, P_curr)
                # 过滤
                valid_indices = self.triangulator.filter_points_by_reprojection_error(new_pts_3d, pts_reg, 
                                                                                      pts_curr, P_reg, P_curr, threshold=3.0)
                if len(valid_indices) > 0:
                    new_pts_3d = new_pts_3d[valid_indices]
                    new_pts_reg = pts_reg[valid_indices]
                    new_pts_curr = pts_curr[valid_indices]
                    # 深度过滤
                    valid_depth_indices = []
                    for i, pt_3d in enumerate(new_pts_3d):
                        depth_reg = (self.camera_poses[reg_cam_idx][:3, :3] @ pt_3d + 
                                   self.camera_poses[reg_cam_idx][:3, 3])[2]
                        depth_curr = (self.camera_poses[img_idx][:3, :3] @ pt_3d + 
                                    self.camera_poses[img_idx][:3, 3])[2]
                        
                        if depth_reg > 0.1 and depth_curr > 0.1 and depth_reg < 100 and depth_curr < 100:
                            valid_depth_indices.append(i)
                    
                    if len(valid_depth_indices) > 0:
                        new_pts_3d = new_pts_3d[valid_depth_indices]
                        new_pts_reg = new_pts_reg[valid_depth_indices]
                        new_pts_curr = new_pts_curr[valid_depth_indices]
                        
                        # 添加到全局点云
                        start_idx = len(self.points_3d)
                        self.points_3d = np.vstack([self.points_3d, new_pts_3d])
                        
                        # 更新观测和颜色
                        for i in range(len(new_pts_3d)):
                            pt_idx = start_idx + i
                            self.point_to_2d[pt_idx] = {reg_cam_idx: new_pts_reg[i], img_idx: new_pts_curr[i]}
                            # 颜色
                            color_reg = img_reg[int(new_pts_reg[i][1]), int(new_pts_reg[i][0])]
                            color_curr = img_curr[int(new_pts_curr[i][1]), int(new_pts_curr[i][0])]
                            avg_color = (color_reg.astype(float) + color_curr.astype(float)) / 2
                            self.point_to_color[pt_idx] = avg_color
                        new_points_added += len(new_pts_3d)
            
            print(f"增加3D点数：{new_points_added}")
            # 更新列表
            registered_cameras.append(img_idx)
            unregistered_cameras.remove(img_idx)
            # 局部光束平差法
            if len(registered_cameras) % 5 == 0:
                self.local_bundle_adjustment(registered_cameras[-5:])

    def visualize(self):
        # 重建结果与可视化
        if self.gt_poses is not None:
            rotation_rmse, translation_rmse = compute_rmse(self.camera_poses, self.gt_poses, self.K)
            if rotation_rmse is not None:
                print(f"旋转RMSE: {rotation_rmse:.6f}")
                print(f"平移RMSE: {translation_rmse:.6f}")
        n_cameras = sum(1 for p in self.camera_poses if p is not None)
        n_points = len(self.points_3d)
        print(f"总照片:{len(self.images)}")
        print(f"注册相机：{n_cameras}")
        print(f"点云数量：{n_points}")
        output_dir = Path('result') / 'templeR'
        output_dir.mkdir(exist_ok=True)

        # 点云颜色
        point_colors = []
        for i in range(len(self.points_3d)):
            if i in self.point_to_color:
                point_colors.append(self.point_to_color[i])
            else:
                point_colors.append([128, 128, 128])
        point_colors = np.array(point_colors)
        
        # 3D点云与相机位姿序列
        self.visualizer.visualize_3d_reconstruction(
            self.points_3d,
            self.camera_poses,
            save_path=str(output_dir/'3d_reconstruction_manual_pnp.png'),
            # save_path=None
        )
        # 相机位姿对比
        # print(self.gt_poses)
        self.visualizer.plot_camera_trajectory(
            self.camera_poses,
            self.gt_poses,
            # save_path=str(output_dir/'camera_trajectory.png'),
            save_path=None
        )
        # np.save(str(output_dir/'points_3d.npy'), self.points_3d)
        # np.save(str(output_dir/'camera_poses.npy'), np.array(self.camera_poses, dtype=object))

    def run(self):
        # 选择最佳初始化帧对
        best_pair = self.find_best_initialization_pair()
        print(f"确定使用初始图像对：{best_pair[0]}，{best_pair[1]}")
        # 初始化重建
        self.initialize_reconstruction(best_pair[0], best_pair[1])
        # 增量重建
        self.reconstruction()
        # 全局光束平差法
        self.global_bundle_adjustment()
        # 评估和可视化
        self.visualize()

# sfm = SfMPipeline('data/trex', use_manual=True)
# sfm.run()

def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Structure from Motion Pipeline')
    parser.add_argument('--data_path', type=str, required=True,
                       help='Path to dataset directory')
    parser.add_argument('--manual', action='store_true',
                       help='Use manual implementation for bonus points')
    parser.add_argument('--downsample', type=int, default=4,
                   help='LLFF dataset downsample factor. Default is 4.')
    
    
    args = parser.parse_args()
    
    # 创建并运行SfM流程
    sfm = SfMPipeline(args.data_path, use_manual=args.manual, downsample=args.downsample)
    sfm.run()

if __name__ == '__main__':
    main()