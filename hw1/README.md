# 嵌入式影像處理程式作業：人臉瞳孔偵測

本專案是一個基於 **Python 3** 與 **OpenCV** 實作的人臉瞳孔辨識系統。本程式不僅能夠自動定位照片中的人臉，還會針對雙眼區域實施多層次的影像濾鏡、幾何校正與特徵檢測，精準定位雙眼的瞳孔中心，並精確計算兩瞳孔之間的距離。

## ⚙️ 專案技術與影像處理流程

為了實作出高可靠度的瞳孔中心擷取，程式在背後結合了多種電腦視覺處理技術，每一個步驟皆扮演著特定的角色：

### 1. 讀取與目標檢測 (Haar Cascades)
程式載入指定的照片，隨即使用兩道 OpenCV 內建的 Haar Cascade 特徵分類器，先掃描出「人臉」；接著對擷取的人臉圖像再次掃描出「雙眼」的大致範圍。這保證了後續影像處理只在正確的範圍內進行。
```python
FaceCascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
EyeCascade = cv2.CascadeClassifier('haarcascade_eye.xml')
Faces = FaceCascade.detectMultiScale(ImgGray, 1.1, 4)
# ...在切出 Face ROI 之後尋找雙眼...
Eyes = EyeCascade.detectMultiScale(FaceRoiGray, 1.1, 4)
```

### 2. Perspective Transform (透視轉換)
由於照片中的人臉可能存在頭部傾斜，程式藉由這兩顆眼睛的座標估算水平傾角，建立一個緊貼雙眼的理想水平方塊（包含校正旋轉的座標推移）。接著利用 `cv2.getPerspectiveTransform` 搭配 `cv2.warpPerspective`，將傾斜的雙眼動態拉平成一個沒有角度干擾的平行影像(`AlignedEyes`)。這讓瞳孔的形狀不會因為傾斜而扭曲變型。
```python
# 基於雙眼中心推算傾斜的旋轉矩陣
RotMat = cv2.getRotationMatrix2D(CenterMid, float(Angle), 1.0)
RotMatInv = cv2.invertAffineTransform(RotMat)
SrcPts = (RotMatInv @ BoxPts.T).T[:, :2].astype(np.float32)

# 執行透視變換拉平眼睛區塊
PerspMat = cv2.getPerspectiveTransform(SrcPts, DstPts)
ImgAlignedEyes = cv2.warpPerspective(ImgOriginal, PerspMat, (RectWidth, RectHeight))
```

### 3. 改為灰階與 Gaussian Blur (高斯模糊)
將透視完成的區域轉交為灰階色彩空間。由於皮膚與眼瞳中存在毛孔、反光與細小雜點，程式對其套用 `cv2.GaussianBlur` 來進行平滑去噪，這是所有邊緣檢測前最重要的預處理動作。
```python
AlignedGray = cv2.cvtColor(ImgAlignedEyes, cv2.COLOR_BGR2GRAY)
ImgBlur = cv2.GaussianBlur(AlignedGray, (7, 7), 0)
```

### 4. Sobel 與 Canny 邊緣偵測
使用 `cv2.Sobel` 取得影像在 X 與 Y 方向的梯度強化，並且依賴 `cv2.Canny` 邊緣檢測法去發掘畫面中銳利的交界點（如眼白與虹膜的邊緣、眼皮皺褶），呈現出清晰的特徵線框圖形。
```python
# Sobel 尋找梯度特徵
SobelX = cv2.Sobel(ImgBlur, cv2.CV_64F, 1, 0, ksize=3)
SobelY = cv2.Sobel(ImgBlur, cv2.CV_64F, 0, 1, ksize=3)
ImgSobel = cv2.convertScaleAbs(cv2.magnitude(SobelX, SobelY))

# Canny 加強嚴格的幾何邊界
ImgCanny = cv2.Canny(ImgBlur, 50, 100)
```

### 5. Binarization (二值化)
利用反相閾值處理 (`cv2.THRESH_BINARY_INV`) 將深色的瞳孔獨立切分出來，當灰階值低於特定門檻（深色）時會被轉為純白亮塊，其餘則是黑色，凸顯了有可能是瞳孔核心的位置。
```python
_, ImgBinary = cv2.threshold(ImgBlur, 65, 255, cv2.THRESH_BINARY_INV)
```

### 6. Contour (尋找輪廓)
利用上一步的二值化影像，透過 `cv2.findContours` 搜尋出所有獨立封閉區域。藉由這項技術尋找周圍可能的物件輪廓，以做為處理與排除的判定。
```python
Contours, _ = cv2.findContours(ImgBinary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
cv2.drawContours(ImgContours, Contours, -1, (0, 255, 0), 2)
```

### 7. Hough Transform (霍夫變換尋圓)
專案瞳孔定位的核心！在模糊後的影像上，呼叫 `cv2.HoughCircles` 在受約束的半徑下搜尋完美的圓圈。
程式聰明地透過「分區」（左眼區、右眼區），避免了多重候選圓的干涉。更進一步地，程式計算這些**候選圓中心的灰階亮度平均值**，由於瞳孔一定是眼窩中最深邃且最黑的地方，這個巧思完全排除了把深邃眉毛或眼袋誤判作瞳孔的機率！
```python
Circles = cv2.HoughCircles(
    ImgBlur, cv2.HOUGH_GRADIENT, dp=1.2, minDist=RectWidth/4,
    param1=100, param2=12, minRadius=2, maxRadius=int(RectHeight/2)
)
```

### 8. 利用 minMaxLoc 微調中心點與成果映射
對於 Hough 挑出的圓，不免因為外部眼眶的不對稱而會產生微微偏置。因此在偵測的半徑範圍內，程式呼叫 `cv2.minMaxLoc` 去搜尋那個方塊裡的「最黑單一像素點」來強制對齊。
獲得精確座標後，這些座標會經由反向透視矩陣轉換，還原至那張最初、可能傾斜的「原圖」中，畫上黃圈紅點。並依賴 `math.dist` 求得瞳孔中心之像素距離。
```python
# 於候選區域內強制搜尋最深的黑點 (中心質心)
_, _, min_loc, _ = cv2.minMaxLoc(roi)

# 利用透視矩陣反推回原圖之傾斜對應座標
OrigPupilLeft = TransformPoint((x, y), PerspMatInv)
OrigPupilRight = TransformPoint((x, y), PerspMatInv)

# 最終計算兩瞳孔距離
PupilDistance = math.dist(OrigPupilLeft, OrigPupilRight)
```

---

### 3. 主程式執行
```bash
python main.py
```
執行後畫面將立即顯示幾種過程的成果視窗，分別展現原始照片以及進行對齊後瞳孔的檢測成果圖。
> 💡 註解：如果想要停止程式，可以在終端機內按下 `Ctrl+C` 或是選取影像視窗後按下 `ESC` 鍵。

## 📊 展示成果

![成果展示](/img/成果展示.png)
