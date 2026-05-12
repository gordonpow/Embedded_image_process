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

    # 2. 色彩過濾 (Color Thresholding) - 只保留黃色與白色的像素
    # 轉換到 HLS 色彩空間
    hls = cv2.cvtColor(img, cv2.COLOR_BGR2HLS)
    
    # 定義白色的範圍 (將 Lightness 門檻降到 140，適應夜間車燈的亮度)
    lower_white = np.array([0, 200, 0], dtype=np.uint8)
    upper_white = np.array([200, 255, 255], dtype=np.uint8)
    white_mask = cv2.inRange(hls, lower_white, upper_white)
    
    # 定義黃色的範圍 (Hue 色相落在黃色區間)
    lower_yellow = np.array([15, 30, 115], dtype=np.uint8)
    upper_yellow = np.array([35, 255, 255], dtype=np.uint8)
    yellow_mask = cv2.inRange(hls, lower_yellow, upper_yellow)
    
    # 聯集兩個遮罩 (白色 或 黃色)
    color_mask = cv2.bitwise_or(white_mask, yellow_mask)
    
    # 將遮罩套用回原圖
    color_filtered_img = cv2.bitwise_and(img, img, mask=color_mask)

    # 3. 影像前處理：將過濾後的圖片轉灰階、模糊並進行 Canny 邊緣偵測
    gray = cv2.cvtColor(color_filtered_img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    
    # 4. 定義感興趣區域 (ROI)
    # 為了避免抓到隔壁車道和下方的儀表板，我們將 ROI 縮小，並把底部提高
    bottom_y = int(height * 0.85)  # 避開畫面最下方的儀表板/引擎蓋
    top_y = int(height * 0.6)      # 車道線消失的遠方
    
    roi_vertices = [
        (int(width * 0.25), bottom_y),
        (int(width * 0.45), top_y),
        (int(width * 0.55), top_y),
        (int(width * 0.75), bottom_y)
    ]
    cropped_edges = region_of_interest(edges, np.array([roi_vertices], np.int32))
    
    # 5. Hough 轉換尋找畫面中的直線 (降低門檻以抓取更多線段)
    lines = cv2.HoughLinesP(cropped_edges, 2, np.pi/180, 50, np.array([]), minLineLength=20, maxLineGap=20)
    
    left_line_x = []
    left_line_y = []
    right_line_x = []
    right_line_y = []
    
    if lines is not None:
        for line in lines:
            for x1, y1, x2, y2 in line:
                slope = (y2 - y1) / (x2 - x1) if (x2 - x1) != 0 else 0
                # 加入更嚴格的斜率限制，避免橫向或過度垂直的雜訊干擾
                if -2.5 < slope < -0.5:
                    left_line_x.extend([x1, x2])
                    left_line_y.extend([y1, y2])
                elif 0.5 < slope < 2.5:
                    right_line_x.extend([x1, x2])
                    right_line_y.extend([y1, y2])

    # 預設頂點 (如果沒找到車道線的防呆機制，給予更接近車道的合理寬度)
    left_bottom = [int(width * 0.3), bottom_y]
    left_top = [int(width * 0.45), top_y]
    right_bottom = [int(width * 0.7), bottom_y]
    right_top = [int(width * 0.55), top_y]

    # 6. 利用多項式擬合找出左右兩條車道線方程式
    if left_line_x and left_line_y:
        poly_left = np.poly1d(np.polyfit(left_line_y, left_line_x, deg=1))
        left_bottom = [int(poly_left(bottom_y)), bottom_y]
        left_top = [int(poly_left(top_y)), top_y]
        
    if right_line_x and right_line_y:
        poly_right = np.poly1d(np.polyfit(right_line_y, right_line_x, deg=1))
        right_bottom = [int(poly_right(bottom_y)), bottom_y]
        right_top = [int(poly_right(top_y)), top_y]

    # 7. 繪製馬路的多邊形 (塗上顯眼顏色，例如半透明的綠色)
    overlay = img.copy()
    road_pts = np.array([[left_bottom, left_top, right_top, right_bottom]], np.int32)
    
    # 填滿多邊形 (BGR: 0, 255, 0 為綠色)
    cv2.fillPoly(overlay, road_pts, (0, 255, 0)) 
    
    # 將顏色圖層與原圖疊加，產生半透明效果 (透明度 alpha 設定為 0.4)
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
