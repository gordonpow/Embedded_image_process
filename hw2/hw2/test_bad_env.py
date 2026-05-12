import cv2
import numpy as np
import glob
import os

def test_bad_env():
    image_paths = glob.glob('images/input/*.png')
    for img_path in image_paths:
        img = cv2.imread(img_path)
        if img is None: continue
        height, width = img.shape[:2]
        
        shifted = cv2.pyrMeanShiftFiltering(img, 15, 30)
        mask = np.zeros((height + 2, width + 2), np.uint8)
        
        # Move seed point up to avoid dashboard
        seed_pt = (int(width / 2), int(height * 0.75))
        
        flags = 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE
        # Increase tolerance for bad lighting
        lo_diff = (40, 40, 40)
        up_diff = (40, 40, 40)
        
        cv2.floodFill(shifted, mask, seed_pt, 255, lo_diff, up_diff, flags)
        
        road_mask = mask[1:height+1, 1:width+1]
        kernel_clean = np.ones((11, 11), np.uint8)
        road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_CLOSE, kernel_clean)
        
        contours, _ = cv2.findContours(road_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        overlay = img.copy()
        if contours:
            valid_contours = []
            for cnt in contours:
                x, y, w, h = cv2.boundingRect(cnt)
                if y + h > height * 0.5: # lower the threshold
                    valid_contours.append(cnt)
                    
            if valid_contours:
                largest_contour = max(valid_contours, key=cv2.contourArea)
                epsilon = 0.005 * cv2.arcLength(largest_contour, True)
                approx = cv2.approxPolyDP(largest_contour, epsilon, True)
                cv2.drawContours(overlay, [approx], -1, (0, 255, 0), -1)

        alpha = 0.4
        result = cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)
        cv2.circle(result, seed_pt, 5, (0, 0, 255), -1) # draw seed pt
        
        filename = os.path.basename(img_path)
        cv2.imwrite(f'out_bad_{filename}', result)

test_bad_env()
