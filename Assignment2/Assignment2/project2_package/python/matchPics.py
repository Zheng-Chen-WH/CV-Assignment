import cv2
import numpy as np

def matchPics(I1, I2, method='BRIEF'):
    """
    Matches features between two images using FAST and BRIEF.

    Args:
        I1 (np): first img
        I2 (np): second img

    Returns:
        locs1(np): (N,2) array for the coordinates of matched point in I1
        locs2(np): (N,2) array for the coordinates of matched point in I2
    """
#MATCHPICS Extract features, obtain their descriptors, and match them!

## Convert images to grayscale, if necessary

## Detect features in both images

## Obtain descriptors for the computed feature locations

## Match features using the descriptors
    # return locs1, locs2
    
    if len(I1.shape) == 3: # confirm RGB/gray
        I1_gray = cv2.cvtColor(I1, cv2.COLOR_BGR2GRAY)
    else:
        I1_gray = I1

    if len(I2.shape) == 3:
        I2_gray = cv2.cvtColor(I2, cv2.COLOR_BGR2GRAY)
    else:
        I2_gray = I2
    if method.upper() == 'BRIEF':    
        # Initialize FAST detector
        fast = cv2.FastFeatureDetector_create()
        # Detect keypoints in both grayscale images
        kp1 = fast.detect(I1_gray, None)
        kp2 = fast.detect(I2_gray, None)

        # Initialize BRIEF descriptor
        brief = cv2.xfeatures2d.BriefDescriptorExtractor_create()
        # Compute descriptors for the keypoints
        kp1, des1 = brief.compute(I1_gray, kp1)
        kp2, des2 = brief.compute(I2_gray, kp2)

        # Initialize Brute-Force Matcher with Hamming distance
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        # Perform k-NN matching with k=2
        matcher = bf.knnMatch(des1, des2, k=2)

    elif method.upper() == 'SIFT':
        # Using SIFT
        sift = cv2.SIFT_create()
        kp1, des1 = sift.detectAndCompute(I1_gray, None)
        kp2, des2 = sift.detectAndCompute(I2_gray, None)

        # Use NORM_L2
        matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)

    if des1 is None or des2 is None:
        # Return empty results
        return np.array([]), np.array([]), [], [], [], []

    matches = matcher.knnMatch(des1, des2, k=2)
    # Apply Lowe's ratio test to filter good matches
    good_matches = []
    matchesMask = [[0, 0] for i in range(len(matches))]
    for i, (m, n) in enumerate(matches):
        if m.distance < 0.5 * n.distance:
            good_matches.append(m)
            # for plotting
            matchesMask[i] = [1, 0]

    # Extract the locations of the good matches
    locs1 = np.float32([kp1[m.queryIdx].pt for m in good_matches])
    locs2 = np.float32([kp2[m.trainIdx].pt for m in good_matches])

    return locs1, locs2, kp1, kp2, matches, matchesMask