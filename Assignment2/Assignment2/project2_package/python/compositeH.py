import cv2
import numpy as np

def compositeH(H2to1, template, img):
    # Note that the homography we compute is from the image to the template;
    # x_template = H2to1 * x_photo
    mask = np.ones(img.shape[:2], dtype=np.uint8) * 255
    out_size = (template.shape[1], template.shape[0]) # (宽度, 高度)
    warped_mask = cv2.warpPerspective(mask, H2to1, out_size)
    warped_img = cv2.warpPerspective(img, H2to1, out_size)
    mask_inv = cv2.bitwise_not(warped_mask)
    desk_with_hole = cv2.bitwise_and(template, template, mask=mask_inv)
    hp_isolated = cv2.bitwise_and(warped_img, warped_img, mask=warped_mask)
    composite_img = cv2.add(desk_with_hole, hp_isolated)

    return composite_img