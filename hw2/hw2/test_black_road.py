import cv2
import numpy as np

def test_black_road(img_path):
    img = cv2.imread(img_path)
    if img is None: return
    height, width = img.shape[:2]

    # Edge-preserving blur to flatten road texture but keep boundaries
    # pyrMeanShiftFiltering is slow but very good for segmentation
    shifted = cv2.pyrMeanShiftFiltering(img, 15, 30)
    
    # We will flood fill from the bottom center
    mask = np.zeros((height + 2, width + 2), np.uint8)
    seed_pt = (int(width / 2), height - 10)
    
    # We want to use a floating range: compare to neighbors
    # This allows it to slowly adapt to lighting changes on the road
    # flags: 255 << 8 means fill the mask with 255. 
    # FLOODFILL_MASK_ONLY means only update the mask.
    flags = 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY
    
    # Let's try floating range (default, don't pass FLOODFILL_FIXED_RANGE)
    # The lo_diff and up_diff specify max difference from neighbor
    lo_diff = (4, 4, 4)
    up_diff = (4, 4, 4)
    
    # Actually, FIXED_RANGE comparing to the seed pixel might be safer if the road is uniform.
    # Let's try FIXED_RANGE first with a larger tolerance.
    # Asphalt is grey, so R, G, B are roughly equal.
    flags_fixed = 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE
    lo_diff_fixed = (30, 30, 30)
    up_diff_fixed = (30, 30, 30)
    
    # Try flood filling on the shifted image
    cv2.floodFill(shifted, mask, seed_pt, 255, lo_diff_fixed, up_diff_fixed, flags_fixed)
    
    road_mask = mask[1:height+1, 1:width+1]
    
    # Clean up
    kernel = np.ones((11, 11), np.uint8)
    road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_CLOSE, kernel)
    
    # Find contours
    contours, _ = cv2.findContours(road_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    overlay = img.copy()
    if contours:
        # filter contours
        valid_contours = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if y + h > height * 0.8:
                valid_contours.append(cnt)
                
        if valid_contours:
            largest_contour = max(valid_contours, key=cv2.contourArea)
            epsilon = 0.005 * cv2.arcLength(largest_contour, True)
            approx = cv2.approxPolyDP(largest_contour, epsilon, True)
            cv2.drawContours(overlay, [approx], -1, (0, 255, 0), -1)

    alpha = 0.4
    result = cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)
    
    cv2.imwrite(f'out_black_{img_path.split("/")[-1]}', result)

test_black_road('images/input/solidWhiteCurve.jpg')
test_black_road('images/input/solidYellowCurve.jpg')
