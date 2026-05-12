# 馬路範圍偵測專案 (Road Area Detection)

這是一個利用傳統影像處理技術（無深度學習）來偵測並標示整片黑色柏油馬路範圍的專案。
本專案採用**均值漂移 (Mean Shift) 結合色彩容差注水法 (Flood Fill)**，能夠不受車道標線的侷限，精準找出真正的道路實體範圍（包含車道與無標線的柏油路肩）。

## 處理流程 (OpenCV 函式應用與參數意義)

以下為本專案 `detect_road.py` 中的核心處理流程、程式碼實作，以及各項參數的詳細意義：

### 1. 影像讀取與前處理 (Mean Shift)
使用 `cv2.pyrMeanShiftFiltering` 將柏油路面細碎的紋理抹平，變成均勻的暗灰色，同時完美保留馬路邊緣的銳利度。
```python
# 1. 讀取圖片
img = cv2.imread(image_path)
height, width = img.shape[:2]

# 2. 均值漂移濾波 (Mean Shift Filtering)
shifted = cv2.pyrMeanShiftFiltering(img, 15, 30)
```
- **`sp=15` (空間視窗半徑)**：設定像素互相影響的物理距離範圍。數值越大，影像越平滑。
- **`sr=30` (色彩視窗半徑)**：設定像素互相影響的色彩差異範圍。30 足以將具有柏油路雜訊的像素視為同一種顏色並將其抹平，但遇到草地（顏色差異大於 30）時就不會混合，藉此保留銳利邊緣。

### 2. 區域擴張 / 注水演算法 (Flood Fill)
從畫面正下方中心點開始「注水」。配合適當的色彩容差，讓水流漫過白線和黃線，自動填滿相連的柏油路面。
```python
# 3. 建立注水用的 mask (比原圖大一圈)
mask = np.zeros((height + 2, width + 2), np.uint8)

# 4. 開始注水 (Flood Fill)
seed_pt = (int(width / 2), int(height * 0.75))
flags = 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE
lo_diff = (40, 40, 40)
up_diff = (40, 40, 40)

cv2.floodFill(shifted, mask, seed_pt, 255, lo_diff, up_diff, flags)
road_mask = mask[1:height+1, 1:width+1]
```
- **`seed_pt` (注水起點)**：設定在 `(width/2, height * 0.75)`，也就是畫面的 75% 高度處，這能有效避開許多行車紀錄器畫面下方 20% 會拍到的「黑色引擎蓋或儀表板」，確保水流真的是倒在道路上。
- **`lo_diff` / `up_diff` (色彩容差)**：設定為 `(40, 40, 40)`，代表允許水流蔓延到與起點顏色相比，RGB 值低或高 40 內的區域。這個較寬的容差能適應夜晚、下雨反光或雪地等嚴苛光照環境。
- **`flags` (模式設定)**：
  - `4`：只向上下左右 4 個相鄰像素注水。
  - `255 << 8`：將注水流過的區域在 Mask 中標示為數值 255 (白色)。
  - `cv2.FLOODFILL_MASK_ONLY`：不改變原圖，只將結果畫在 Mask 上。
  - `cv2.FLOODFILL_FIXED_RANGE`：固定與「注水起點」的顏色做比較，防止水流在漸變光影中無限制地蔓延到山上。

### 3. 遮罩破洞填補 (Morphological Operations)
使用形態學的「閉運算」將注水過程中遺留的小坑洞補齊。
```python
# 利用 Closing (閉運算) 把馬路裡可能沒有淹到水的小坑洞補起來
kernel_clean = np.ones((11, 11), np.uint8)
road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_CLOSE, kernel_clean)
```
- **`cv2.MORPH_CLOSE` (閉運算)**：先膨脹再侵蝕的過程。可以將遮罩內部的黑色小坑洞填滿，但不改變整體的外部邊界。
- **`kernel_clean` (卷積核)**：設定為 `11x11` 的矩陣。矩陣越大，能填補的破洞範圍就越大。

### 4. 尋找與平滑化馬路輪廓
找出最大的輪廓區塊，並使用多邊形近似減少邊緣的鋸齒狀。
```python
# 6. 畫出範圍並上色
contours, _ = cv2.findContours(road_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
# ... 過濾掉畫面上半部的雜訊 ...
largest_contour = max(valid_contours, key=cv2.contourArea)

# 使用 approxPolyDP 讓輪廓平滑一點
epsilon = 0.005 * cv2.arcLength(largest_contour, True)
approx = cv2.approxPolyDP(largest_contour, epsilon, True)
```
- **`cv2.RETR_EXTERNAL`**：只抓取最外層的輪廓，忽略馬路內部可能的任何小輪廓。
- **`cv2.CHAIN_APPROX_SIMPLE`**：壓縮直線區段，只保留端點座標，大幅減少計算量與記憶體消耗。
- **`epsilon` (近似精度)**：設定為輪廓總周長 (`arcLength`) 的 0.5%。數值越大，多邊形邊緣越平滑，但也可能越失真；0.5% 能兼顧平滑度與貼合度。

### 5. 繪製與疊加圖層
將平滑化後的馬路多邊形填滿綠色，並與原始影像進行 Alpha 混合，達成半透明效果。
```python
overlay = img.copy()
cv2.drawContours(overlay, [approx], -1, (0, 255, 0), -1)

# 7. 將顏色圖層與原圖疊加
alpha = 0.4
result = cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)
cv2.imwrite(output_path, result)
```
- **`-1` (輪廓索引與線條粗細)**：
  - 在 `drawContours` 第二個 `-1` 代表繪製所有傳入的輪廓。
  - 第三個 `-1` 代表「填滿」該多邊形，而不是只畫中空的線條。
- **`(0, 255, 0)` (顏色)**：BGR 格式，純綠色。
- **`alpha=0.4` (透明度權重)**：將畫了綠色的 `overlay` 乘以 0.4，將原圖 `img` 乘以 `0.6 (即 1 - alpha)` 疊加，創造出 40% 不透明度的綠色覆蓋層。

---

## 成果展示

**左邊為原始圖片 (Input)，右邊為處理後的成果 (Output)**：

### 一般道路測試
| 原始圖片 (Input) | 處理後 (Output) |
| :---: | :---: |
| <img src="images/input/solidWhiteCurve.jpg" width="400"> | <img src="images/output/solidWhiteCurve.jpg" width="400"> |
| <img src="images/input/solidYellowCurve.jpg" width="400"> | <img src="images/output/solidYellowCurve.jpg" width="400"> |
| <img src="images/input/solidWhiteRight.jpg" width="400"> | <img src="images/output/solidWhiteRight.jpg" width="400"> |
| <img src="images/input/solidYellowLeft.jpg" width="400"> | <img src="images/output/solidYellowLeft.jpg" width="400"> |
| <img src="images/input/whiteCarLaneSwitch.jpg" width="400"> | <img src="images/output/whiteCarLaneSwitch.jpg" width="400"> |

### 嚴苛場景測試 (極端氣候/無標線)
本演算法由於不依賴車道標線，而是透過實體路面平滑化與注水，因此在充滿挑戰的光照或天氣條件下，依然能展現強大的魯棒性 (Robustness)：

| 原始圖片 (Input) | 處理後 (Output) |
| :---: | :---: |
| **白天/鄉間小路 (無標線)**<br><img src="images/input/country_road_1778604264041.png" width="400"> | <img src="images/output/country_road_1778604264041.png" width="400"> |
| **下雨天 (積水反光)**<br><img src="images/input/rainy_road_1778604245467.png" width="400"> | <img src="images/output/rainy_road_1778604245467.png" width="400"> |
| **雪天 (被白雪覆蓋)**<br><img src="images/input/snow_road_1778604278288.png" width="400"> | <img src="images/output/snow_road_1778604278288.png" width="400"> |
| **夜晚 (極低光源)**<br><img src="images/input/night_road_1778604231304.png" width="400"> | <img src="images/output/night_road_1778604231304.png" width="400"> |
