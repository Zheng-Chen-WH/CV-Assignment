# Q2.1

import cv2
import matplotlib.pyplot as plt
import os
from matchPics import matchPics

# Load the images
cv_cover = cv2.imread('./data/cv_cover.jpg')
cv_desk = cv2.imread('./data/cv_desk.png')
# print(f"cv_cover:{cv_cover}\ncv_desk:{cv_desk}")

# Match the features
locs1, locs2, kp1, kp2, matches, matchesMask = matchPics(cv_cover, cv_desk)


# Display the matched features
match_result = cv2.drawMatchesKnn(cv_cover, kp1, cv_desk, kp2, matches, None, matchesMask=matchesMask, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
cv2.imshow('show all matchings', match_result)

output_filename = 'Task_2.1_matches_result.png'
output_folder = './results' 
if not os.path.exists(output_folder):
    os.makedirs(output_folder) 
output_path = os.path.join(output_folder, output_filename)

# save result as picture
success = cv2.imwrite(output_path, match_result)
cv2.waitKey()