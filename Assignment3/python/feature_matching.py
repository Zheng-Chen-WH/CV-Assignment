import cv2
import numpy as np

class FeatureMatcher:
    def __init__(self, method='sift', ratio_threshold=0.7):
        self.method = method
        self.ratio_threshold = ratio_threshold
        
        # 直接调用cv2的方法
        if method == 'sift':
            self.detector = cv2.SIFT_create(nfeatures=8000, contrastThreshold=0.04, edgeThreshold=10)
        elif method == 'orb':
            self.detector = cv2.ORB_create(nfeatures=8000)
        
        if method == 'sift':
            FLANN_INDEX_KDTREE = 1
            index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
            search_params = dict(checks=50)
            self.matcher = cv2.FlannBasedMatcher(index_params, search_params)
        else:
            self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    
    def match_image_pair(self, img1, img2):
        # 检测特征点并计算描述子
        gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        kp1, desc1 = self.detector.detectAndCompute(gray1, None)
        gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
        kp2, desc2 = self.detector.detectAndCompute(gray2, None)
        
        # 匹配两组描述子
        matches = self.matcher.knnMatch(desc1, desc2, k=2)
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < self.ratio_threshold * n.distance:
                    good_matches.append(m)
        
        # print("匹配：",len(matches))
        if len(good_matches) == 0:
            return np.array([]), np.array([]), kp1, kp2, good_matches
        
        # 从匹配结果中提取对应点坐标
        pts1 = np.float32([kp1[m.queryIdx].pt for m in good_matches])
        pts2 = np.float32([kp2[m.trainIdx].pt for m in good_matches])
        
        return pts1, pts2, kp1, kp2, matches