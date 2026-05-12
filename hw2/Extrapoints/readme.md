# OpenCV 車道線範圍偵測專案 (Extrapoints)

這個專案利用 OpenCV 電腦視覺函式庫，透過色彩過濾、邊緣偵測與霍夫轉換 (Hough Transform)，自動標示出行車記錄器畫面中的左右車道線，並以半透明綠色多邊形填滿車道範圍，呈現出車輛的可行駛區域。

## 影像處理順序與 OpenCV 函式應用

以下依照程式執行順序，介紹本專案運用到的 OpenCV 函式、直接擷取現有的程式碼，並詳細解釋各個參數的意義：

### 1. 讀取圖片

將原始圖片讀入為 numpy 陣列格式。

```python
    # 1. 讀取圖片
    img = cv2.imread(image_path)
```

**參數與意義：**
*   `image_path` (字串): 欲讀取的圖片檔案路徑。函式會將其轉換為 BGR 色彩空間的像素矩陣。

### 2. 色彩過濾 (Color Thresholding)

為了在複雜的光影與環境中穩定找出車道線，我們將影像轉換到 HLS 色彩空間，並針對「白色」和「黃色」這兩種常見的車道線顏色進行過濾，最後套用回原圖。

```python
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
```

**參數與意義：**
*   `cv2.cvtColor` 參數：
    *   `img`: 輸入的 BGR 圖片。
    *   `cv2.COLOR_BGR2HLS`: 指定將 BGR 轉換為 HLS (Hue, Lightness, Saturation) 色彩空間，這比起單純的 RGB 對於光線變化的抵抗力更強。
*   `cv2.inRange` 參數：
    *   `hls`: HLS 格式的圖片。
    *   `lower_...`, `upper_...`: 色彩範圍的上下界。在範圍內的像素會變成 255 (白色)，在範圍外的像素變成 0 (黑色)，產出二值化遮罩。
*   `cv2.bitwise_or` 參數：將白色和黃色的遮罩進行布林「聯集 (OR)」運算，只要符合其中一種顏色都會被保留。
*   `cv2.bitwise_and` 參數：
    *   `img, img`: 兩張要進行交集 (AND) 運算的圖片。
    *   `mask=color_mask`: 只有當 `mask` 中的像素值為 255 時，才保留原圖 `img` 中對應位置的顏色。這能將車道線以外的雜訊濾除為黑色。

### 3. 影像前處理與邊緣偵測

將過濾完顏色的圖片轉為灰階，進行模糊處理以去除細微雜訊，最後使用 Canny 演算法找出影像中的輪廓邊緣。

```python
    # 3. 影像前處理：將過濾後的圖片轉灰階、模糊並進行 Canny 邊緣偵測
    gray = cv2.cvtColor(color_filtered_img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
```

**參數與意義：**
*   `cv2.cvtColor(..., cv2.COLOR_BGR2GRAY)`: 將過濾後的彩色圖片轉為單通道的灰階影像，以減少計算量並凸顯亮度變化。
*   `cv2.GaussianBlur` 參數：
    *   `gray`: 灰階影像。
    *   `(5, 5)`: 高斯模糊的核 (Kernel) 大小，會取 5x5 像素的加權平均。
    *   `0`: X 方向的標準差 (sigmaX)，設定 0 會根據 kernel size 自動計算。
*   `cv2.Canny` 參數：
    *   `blur`: 模糊化後的影像。
    *   `50` (低門檻): 邊緣強度的低閾值。
    *   `150` (高門檻): 邊緣強度的高閾值。梯度高於 150 必定視為邊緣，在 50~150 之間且與確認邊緣相連的才會保留。

### 4. 裁切感興趣區域 (Region of Interest, ROI)

排除天空、樹木以及畫面下方的儀表板，只保留車道所在的梯形區域，避免其他線條雜訊干擾判斷。

```python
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
```
*(搭配 `region_of_interest` 函數中的 `cv2.fillPoly` 和 `cv2.bitwise_and`)*

**參數與意義：**
*   `roi_vertices`: 以畫面長寬比例定義出的梯形四個頂點座標。
*   `cv2.fillPoly`: 畫一個多邊形。將梯形範圍內部填滿 255 (白色)，作為遮罩。
*   `cv2.bitwise_and(img, mask)`: 將邊緣影像與遮罩進行 AND 運算，只保留遮罩內部的邊緣線段，將遮罩外的雜訊清為 0。

### 5. 霍夫轉換尋找直線 (Hough Transform)

在 ROI 內的邊緣像素中，找出構成直線的線段。

```python
    # 5. Hough 轉換尋找畫面中的直線 (降低門檻以抓取更多線段)
    lines = cv2.HoughLinesP(cropped_edges, 2, np.pi/180, 50, np.array([]), minLineLength=20, maxLineGap=20)
```

**參數與意義：**
*   `cropped_edges`: 經過 ROI 裁切的 Canny 邊緣二值化影像。
*   `2` (rho): 霍夫空間中的距離解析度（像素），這裡設定為 2 像素。
*   `np.pi/180` (theta): 霍夫空間中的角度解析度（弧度，這裡代表 1 度）。
*   `50` (threshold): 閾值，最少需要 50 個交點才判定為一條線。
*   `minLineLength=20`: 構成線段的最小長度（像素），短於 20 像素的微小線段會被捨棄。
*   `maxLineGap=20`: 允許將斷裂的邊緣像素連成一條線的最大間隔距離（像素），可以幫助把虛線或磨損的車道線連起來。

### 6. 多項式擬合與多邊形繪製

將找到的零碎線段依照斜率分為左、右車道線，再用一次多項式 (直線) 擬合出平滑且完整的左右車界線。最後將左右界線連接，塗上顏色。

```python
    # 6. 利用多項式擬合找出左右兩條車道線方程式
    # ... 省略透過斜率收集左右車道線段座標點的部分 ...
    if left_line_x and left_line_y:
        poly_left = np.poly1d(np.polyfit(left_line_y, left_line_x, deg=1))
        # ...
        
    # 7. 繪製馬路的多邊形 (塗上顯眼顏色，例如半透明的綠色)
    overlay = img.copy()
    road_pts = np.array([[left_bottom, left_top, right_top, right_bottom]], np.int32)
    
    # 填滿多邊形 (BGR: 0, 255, 0 為綠色)
    cv2.fillPoly(overlay, road_pts, (0, 255, 0)) 
```

**參數與意義：**
*   `np.polyfit(y, x, deg=1)`: 考慮到畫面越遠處越容易受到透視影響導致垂直斜率問題，這裡我們以 y 值來預測 x 值。利用最小平方法擬合一次多項式（直線 $x = a*y + b$）。
*   `np.poly1d(...)`: 將擬合出的係數轉換為一維多項式函數，可以直接傳入 y 值（垂直座標）計算出平滑延長後的 x 座標，藉此算出車道的 4 個頂點。
*   `cv2.fillPoly` 參數：
    *   `overlay`: 繪製目標圖層。
    *   `road_pts`: 將擬合出來的左右界線頂點組合而成的封閉四邊形座標。
    *   `(0, 255, 0)`: 多邊形內部填滿的顏色（純綠色）。

### 7. 影像疊加 (Image Blending)

最後將塗上綠色車道區域的圖層與原始行車畫面進行疊加混合。

```python
    # 將顏色圖層與原圖疊加，產生半透明效果 (透明度 alpha 設定為 0.4)
    alpha = 0.4
    result = cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)
```

**參數與意義：**
*   `overlay`: 包含綠色填滿區塊的圖層。
*   `alpha` (`0.4`): `overlay` 圖層的權重 (不透明度佔 40%)。
*   `img`: 原始行車畫面。
*   `1 - alpha` (`0.6`): 原始畫面的權重。
*   `0` (gamma): 額外加到每個像素的數值，這裡設定為 0。此運算使得綠色區塊變得半透明，不會遮擋到底下的路面標線或障礙物。

---

## 成果展示

下表為程式處理的結果對比。左側為原始輸入行車畫面 (Input)，右側為系統透過色彩過濾、邊緣偵測與霍夫轉換處理後，找出並標示半透明綠色車道範圍的輸出結果 (Output)。

### 一般道路測試
| 原始圖片 (Input) | 處理後 (Output) |
| :---: | :---: |
| <img src="images/input/solidWhiteCurve.jpg" width="400"> | <img src="images/output/solidWhiteCurve.jpg" width="400"> |
| <img src="images/input/solidWhiteRight.jpg" width="400"> | <img src="images/output/solidWhiteRight.jpg" width="400"> |
| <img src="images/input/solidYellowCurve.jpg" width="400"> | <img src="images/output/solidYellowCurve.jpg" width="400"> |
| <img src="images/input/solidYellowCurve2.jpg" width="400"> | <img src="images/output/solidYellowCurve2.jpg" width="400"> |
| <img src="images/input/solidYellowLeft.jpg" width="400"> | <img src="images/output/solidYellowLeft.jpg" width="400"> |
| <img src="images/input/whiteCarLaneSwitch.jpg" width="400"> | <img src="images/output/whiteCarLaneSwitch.jpg" width="400"> |

### 嚴苛場景測試 (極端氣候/無標線)
| 原始圖片 (Input) | 處理後 (Output) |
| :---: | :---: |
| **白天/鄉間小路 (無標線)**<br><img src="images/input/country_road_1778604264041.png" width="400"> | <img src="images/output/country_road_1778604264041.png" width="400"> |
| **下雨天 (積水反光)**<br><img src="images/input/rainy_road_1778604245467.png" width="400"> | <img src="images/output/rainy_road_1778604245467.png" width="400"> |
| **雪天 (被白雪覆蓋)**<br><img src="images/input/snow_road_1778604278288.png" width="400"> | <img src="images/output/snow_road_1778604278288.png" width="400"> |
| **夜晚 (極低光源)**<br><img src="images/input/night_road_1778604231304.png" width="400"> | <img src="images/output/night_road_1778604231304.png" width="400"> |
