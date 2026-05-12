import cv2
import numpy as np
import requests
import os
import glob

def download_image(url, filename):
    """從網路下載測試用的道路圖片"""
    if not os.path.exists(filename):
        print(f"正在下載測試圖片 {filename}...")
        with open(filename, 'wb') as f:
            f.write(requests.get(url).content)
        print("下載完成。")

def region_of_interest(img, vertices):
    """裁切感興趣區域 (只保留圖片下半部的馬路範圍)"""
    mask = np.zeros_like(img)
    cv2.fillPoly(mask, vertices, 255)
    masked_image = cv2.bitwise_and(img, mask)
    return masked_image

def find_road(image_path, output_path):
    # 1. 讀取圖片
    img = cv2.imread(image_path)
    if img is None:
        print("無法讀取圖片。")
        return
        
    height, width = img.shape[:2]

    # 2. 均值漂移濾波 (Mean Shift Filtering)
    # 這會把柏油路的細碎紋理抹平，變成均勻的顏色，但保留邊緣的銳利度
    shifted = cv2.pyrMeanShiftFiltering(img, 15, 30)
    
    # 3. 建立注水用的 mask (比原圖大一圈)
    mask = np.zeros((height + 2, width + 2), np.uint8)
    
    # 4. 開始注水 (Flood Fill)
    # 設定注水起點：畫面的 75% 高度中心點 (避開下方可能出現的引擎蓋或儀表板)
    seed_pt = (int(width / 2), int(height * 0.75))
    
    # 設定參數：填入數值 255，並且只更新 mask (FLOODFILL_MASK_ONLY)
    # 加入 FLOODFILL_FIXED_RANGE 確保容差是相對於原始起點顏色，避免水流漸漸變色蔓延到山上
    flags = 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE
    
    # 色彩容差 (RGB 各自的允許差異範圍)，設定為 40 以適應夜晚或雪地的極端反光與陰影
    lo_diff = (40, 40, 40)
    up_diff = (40, 40, 40)
    
    # 在平滑化後的影像上注水
    cv2.floodFill(shifted, mask, seed_pt, 255, lo_diff, up_diff, flags)
    
    # 5. 提取注水後的結果
    # 取回原本大小的遮罩
    road_mask = mask[1:height+1, 1:width+1]
    
    # 利用 Closing (閉運算) 把馬路裡可能沒有淹到水的小坑洞補起來
    kernel_clean = np.ones((11, 11), np.uint8)
    road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_CLOSE, kernel_clean)
    
    # 6. 畫出範圍並上色
    contours, _ = cv2.findContours(road_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    overlay = img.copy()
    if contours:
        valid_contours = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            # 確保注水區塊在畫面下方
            if y + h > height * 0.8:
                valid_contours.append(cnt)
                
        if valid_contours:
            # 取最大面積的區塊作為整片馬路
            largest_contour = max(valid_contours, key=cv2.contourArea)
            
            # 使用 approxPolyDP 讓輪廓平滑一點
            epsilon = 0.005 * cv2.arcLength(largest_contour, True)
            approx = cv2.approxPolyDP(largest_contour, epsilon, True)
            
            # 填上顯眼的半透明綠色
            cv2.drawContours(overlay, [approx], -1, (0, 255, 0), -1)

    # 7. 將顏色圖層與原圖疊加
    alpha = 0.4
    result = cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)
    
    # 儲存結果並顯示
    cv2.imwrite(output_path, result)
    print(f"處理完成！結果已儲存至 {output_path}")

def process_batch(input_dir, output_dir):
    """批量處理資料夾內的所有圖片"""
    image_paths = glob.glob(os.path.join(input_dir, "*.jpg")) + glob.glob(os.path.join(input_dir, "*.png"))
    if not image_paths:
        print(f"在 {input_dir} 中找不到任何圖片。")
        return
        
    for img_path in image_paths:
        filename = os.path.basename(img_path)
        output_path = os.path.join(output_dir, filename)
        print(f"正在處理: {filename} ...")
        find_road(img_path, output_path)

if __name__ == "__main__":
    # 定義資料夾路徑
    base_dir = "images"
    input_dir = os.path.join(base_dir, "input")
    output_dir = os.path.join(base_dir, "output")
    
    # 自動建立資料夾 (如果不存在的話)
    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    
    # 準備測試用的多張開源影像 URL
    base_url = "https://raw.githubusercontent.com/udacity/CarND-LaneLines-P1/master/test_images/"
    test_images = [
        "solidWhiteRight.jpg",
        "solidYellowCurve.jpg",
        "solidYellowLeft.jpg",
        "whiteCarLaneSwitch.jpg",
        "solidWhiteCurve.jpg",
        "solidYellowCurve2.jpg"
    ]
    
    # 批量下載圖片到原始圖片資料夾 (若已存在則會跳過)
    print("--- 檢查並下載測試圖片 ---")
    for img_name in test_images:
        url = base_url + img_name
        filepath = os.path.join(input_dir, img_name)
        download_image(url, filepath)
        
    # 開始批量處理
    print("\n--- 開始批量處理圖片 ---")
    process_batch(input_dir, output_dir)
    print("--- 所有圖片處理完成 ---")
