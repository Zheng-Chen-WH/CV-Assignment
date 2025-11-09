import numpy as np
import cv2
import os
import glob
from pathlib import Path

def detect_dataset_type(data_path):
    if os.path.exists(os.path.join(data_path, 'poses_bounds.npy')):
        return 'llff'
    elif os.path.exists(os.path.join(data_path, 'camera.txt')):
        return 'temple'

def load_images(data_path, downsample=4):
    """
    加载图像，支持LLFF和Temple格式
    
    Args:
        data_path: 数据集路径
        downsample: 对于LLFF数据集，使用images_4或images_8
                   downsample=1: images (原始)
                   downsample=4: images_4
                   downsample=8: images_8
    """
    dataset_type = detect_dataset_type(data_path)
    
    if dataset_type == 'llff':
        # LLFF
        if downsample == 1:
            img_dir = os.path.join(data_path, 'images')
        elif downsample == 4:
            img_dir = os.path.join(data_path, 'images_4')
        elif downsample == 8:
            img_dir = os.path.join(data_path, 'images_8')

        image_files = sorted(glob.glob(os.path.join(img_dir, '*.jpg')) + 
                           glob.glob(os.path.join(img_dir, '*.JPG')) +
                           glob.glob(os.path.join(img_dir, '*.png')))
    else:
        # TempleRing
        img_dir = os.path.join(data_path)
        image_files = sorted(glob.glob(os.path.join(img_dir, '*.jpg')) + 
                           glob.glob(os.path.join(img_dir, '*.JPG')) +
                           glob.glob(os.path.join(img_dir, '*.png')))

    images = []
    for img_file in image_files:
        img = cv2.imread(img_file)
        images.append(img)
    
    return images

def load_llff_poses_bounds(data_path):
    """
    加载poses_bounds.npy文件
    Returns:
        poses: (N, 3, 5) - 相机位姿矩阵
        bds: (N, 2) - 深度边界
        hwf: (3,) - [height, width, focal]
    """
    poses_bounds_path = os.path.join(data_path, 'poses_bounds.npy')
    # print(poses_arr.shape())
    poses_arr = np.load(poses_bounds_path)  # (N, 17)
    
    # 分解数据
    poses = poses_arr[:, :-2].reshape([-1, 3, 5])  # (N, 3, 5)
    bds = poses_arr[:, -2:]  # (N, 2)
    
    # 提取hwf,取第一张
    hwf = poses[0, :, -1]  # (3,)
    
    # print(f"图片数：{len(poses)}")
    # print(f"图片尺寸{int(hwf[0])}x{int(hwf[1])}")
    # print(f"焦距：{hwf[2]:.2f}")
    return poses, bds, hwf

def load_camera_param(data_path, downsample=4):
    """
    兼容格式的相机内参矩阵K加载
    """
    dataset_type = detect_dataset_type(data_path)
    
    if dataset_type == 'llff':
        # LLFF格式：从poses_bounds.npy中提取
        _, _, hwf = load_llff_poses_bounds(data_path)
        h, w, focal = hwf
        
        # 根据降采样调整
        h = h / downsample
        w = w / downsample
        focal = focal / downsample
        
        # 构建内参矩阵
        K = np.array([
            [focal, 0, w/2],
            [0, focal, h/2],
            [0, 0, 1]
        ])
        
    elif dataset_type == 'temple':
        # Temple格式从txt读取
        K_path = os.path.join(data_path, 'camera.txt')
        K = np.loadtxt(K_path)  
    return K

def load_ground_truth_poses(data_path):
    # 加载llff的ground truth相机位姿
    # LLFF从poses_bounds.npy中提取
    poses_llff, _, _ = load_llff_poses_bounds(data_path)
    
    # 转换LLFF格式到标准格式
    poses = []
    for i in range(len(poses_llff)):
        # LLFF格式: (3, 5) = [down, right, -forward, translation, hwf]
        # 标准格式: (3, 4) = [R | t]
        
        pose_llff = poses_llff[i, :, :4]  # (3, 4)
        
        # LLFF坐标系转换
        # LLFF: [down, right, backward]
        # OpenCV: [right, down, forward]
        # 需要变换矩阵
        
        # 提取旋转和平移
        R_llff = pose_llff[:, :3]  # (3, 3)
        t_llff = pose_llff[:, 3]   # (3,)
        
        # 坐标系转换
        # 从LLFF [down, right, -forward] 到 OpenCV [right, down, forward]
        transform = np.array([
            [0, 1, 0],
            [1, 0, 0],
            [0, 0, -1]
        ])
        
        R = transform @ R_llff
        t = transform @ t_llff
        pose = np.hstack([R, t.reshape(3, 1)])
        poses.append(pose)
    
    return poses

def compute_rmse(estimated_poses, gt_poses, K):
    # 计算估计位姿和ground truth之间的RMSE
    # 过滤有效的位姿
    valid_pairs = []
    for est_pose, gt_pose in zip(estimated_poses, gt_poses):
        if est_pose is not None and gt_pose is not None:
            valid_pairs.append((est_pose, gt_pose))
    
    if len(valid_pairs) < 2:
        return None, None
    
    # 对齐尺度和坐标系（使用第一个相机作为参考）
    rotation_errors = []
    translation_errors = []
    
    for est_pose, gt_pose in valid_pairs:
        # 旋转误差（Frobenius范数）
        R_est = est_pose[:3, :3]
        R_gt = gt_pose[:3, :3]
        R_error = np.linalg.norm(R_est - R_gt, 'fro') #（Frobenius范数）
        rotation_errors.append(R_error)
        
        # 平移误差
        t_est = est_pose[:3, 3]
        t_gt = gt_pose[:3, 3]
        t_error = np.linalg.norm(t_est - t_gt)
        translation_errors.append(t_error)
    
    rotation_rmse = np.sqrt(np.mean(np.array(rotation_errors) ** 2))
    translation_rmse = np.sqrt(np.mean(np.array(translation_errors) ** 2))
    
    return rotation_rmse, translation_rmse
