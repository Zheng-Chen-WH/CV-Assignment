import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from matchPics import matchPics

def rotate_image(image, angle):
    """
    rotate images with OpenCV
    """
    # get center point
    (h, w) = image.shape[:2]
    (cX, cY) = (w // 2, h // 2)

    # # get rotation matrix
    M = cv2.getRotationMatrix2D((cX, cY), angle, 1.0)
    cos = np.abs(M[0, 0])
    sin = np.abs(M[0, 1])
    
    # calculate new height and width
    new_W = int((h * sin) + (w * cos))
    new_H = int((h * cos) + (w * sin))
    M[0, 2] += (new_W / 2) - cX
    M[1, 2] += (new_H / 2) - cY

    rotated = cv2.warpAffine(image, M, (new_H, new_W))
    return rotated

# Read the image and convert to grayscale if necessary
original_img = cv2.imread('./data/cv_cover.jpg')

# Create a histogram to store the results
angles = range(0, 361, 10)
histogram = {angle: 0 for angle in angles}
output_folder = './results'

for angle in angles:
    print(f"Processing angle: {angle} degrees")
    
    # Rotate the image
    rotated_img = rotate_image(original_img, angle)

    # Match features using BRIEF
    locs1, locs2, kp1, kp2, matches, matchesMask = matchPics(original_img, rotated_img, method="SIFT")
    print(locs1)
    num_matches = locs1.shape[0]

    # Update histogram
    histogram[angle] = num_matches
    print(f"Found {num_matches} matches.")

    if angle in [0, 30, 90]:
        match_result = cv2.drawMatchesKnn(original_img, kp1, rotated_img, kp2, matches, None, matchesMask=matchesMask, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

        output_filename = f'Task_2.2_matches_result_{angle}_SIFT.png'
        output_folder = './results'
        output_path = os.path.join(output_folder, output_filename)

        # save result as picture
        success = cv2.imwrite(output_path, match_result)
        cv2.waitKey()
        pass # 暂时留空，重点是直方图

# Display histogram
angle_list = list(histogram.keys())
match_counts = list(histogram.values())

plt.figure(figsize=(12, 6))
plt.bar(angle_list, match_counts, width=8, align='center', label='SIFT Matches')
plt.title('Match_result-Rotation')
plt.xlabel('Rotation Angle (degrees)')
plt.ylabel('Number of Good Matches')
plt.xticks(np.arange(0, 361, 30))
plt.grid(axis='y', linestyle='--')
plt.legend()
plt.savefig(f'{output_folder}/rotation_histogram.png')
plt.show()
