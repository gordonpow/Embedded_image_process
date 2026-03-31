import cv2
import numpy as np
import math

def FindPupils():
    # 1. 讀取並馬上顯示原圖
    ImgPath = 'test_image.jpg'
    ImgOriginal = cv2.imread(ImgPath)
    
    if ImgOriginal is None:
        print("讀取圖片失敗，請確定有 test_image.jpg 檔案。")
        return

    # 顯示原圖
    cv2.imshow('01 - Original', ImgOriginal)
    cv2.waitKey(1) # 暫停一下讓視窗出現

    # 載入 Haar Cascade
    FaceCascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
    EyeCascade = cv2.CascadeClassifier('haarcascade_eye.xml')

    # 轉灰階
    ImgGray = cv2.cvtColor(ImgOriginal, cv2.COLOR_BGR2GRAY)
    
    # 偵測臉部
    Faces = FaceCascade.detectMultiScale(ImgGray, 1.1, 4)
    if len(Faces) == 0:
        print("未偵測到人臉。")
        cv2.waitKey(0)
        return

    # 取第一個偵測到的臉
    (FaceX, FaceY, FaceW, FaceH) = Faces[0]
    
    # 截取人臉區域
    FaceRoiGray = ImgGray[FaceY:FaceY+FaceH, FaceX:FaceX+FaceW]
    
    # 在人臉區域中偵測眼睛
    Eyes = EyeCascade.detectMultiScale(FaceRoiGray, 1.1, 4)
    if len(Eyes) < 2:
        print("未偵測到足夠的眼睛（請確保臉部正對鏡頭且雙眼清晰）。")
        cv2.waitKey(0)
        return

    # 排序眼睛，確保左邊是左眼
    Eyes = sorted(Eyes, key=lambda e: e[0])
    EyeRight = Eyes[1] # 右眼 (畫面上的右邊)
    EyeLeft = Eyes[0]  # 左眼 (畫面上的左邊)
    
    # 找到兩眼中心座標 (相對於原圖)
    CenterLeft = (FaceX + EyeLeft[0] + EyeLeft[2] // 2, FaceY + EyeLeft[1] + EyeLeft[3] // 2)
    CenterRight = (FaceX + EyeRight[0] + EyeRight[2] // 2, FaceY + EyeRight[1] + EyeRight[3] // 2)

    # 算出雙眼傾斜角度
    DeltaY = CenterRight[1] - CenterLeft[1]
    DeltaX = CenterRight[0] - CenterLeft[0]
    Angle = math.degrees(math.atan2(DeltaY, DeltaX))

    # 進行 Perspective Transform (透視轉換)，將傾斜的雙眼區域拉平至特定矩形
    # 這裡我們取一個人臉的包圍框，稍微旋轉
    # 建立原圖中涵蓋雙眼周圍的四個多邊形頂點
    RectWidth = int(np.linalg.norm((DeltaX, DeltaY))) * 2
    RectHeight = int(RectWidth * 0.4)
    
    DstPts = np.array([
        [0, 0],
        [RectWidth - 1, 0],
        [RectWidth - 1, RectHeight - 1],
        [0, RectHeight - 1]
    ], dtype="float32")

    # 我們取得雙眼中心點的旋轉矩陣來推算原圖中正確的四個點，以實作 Perspective Transform
    CenterMid = (float((CenterLeft[0] + CenterRight[0]) / 2), float((CenterLeft[1] + CenterRight[1]) / 2))
    RotMat = cv2.getRotationMatrix2D(CenterMid, float(Angle), 1.0)
    
    # 透視變換的對應來源點，以旋轉中心的真實座標往外擴展，由矩形旋轉回去得到原圖傾斜框
    BoxPts = np.array([
        [CenterMid[0] - RectWidth/2, CenterMid[1] - RectHeight/2, 1],
        [CenterMid[0] + RectWidth/2, CenterMid[1] - RectHeight/2, 1],
        [CenterMid[0] + RectWidth/2, CenterMid[1] + RectHeight/2, 1],
        [CenterMid[0] - RectWidth/2, CenterMid[1] + RectHeight/2, 1]
    ])
    RotMatInv = cv2.invertAffineTransform(RotMat)
    SrcPts = (RotMatInv @ BoxPts.T).T[:, :2].astype(np.float32)

    # 透視變換矩陣 M
    PerspMat = cv2.getPerspectiveTransform(SrcPts, DstPts)
    ImgAlignedEyes = cv2.warpPerspective(ImgOriginal, PerspMat, (RectWidth, RectHeight))
    # cv2.imshow('02 - Perspective Transform (Eyes Aligned)', ImgAlignedEyes) # 隱藏多餘視窗

    # 將校正後的眼睛區域轉灰階
    AlignedGray = cv2.cvtColor(ImgAlignedEyes, cv2.COLOR_BGR2GRAY)

    # Gaussian Blur (高斯模糊)
    ImgBlur = cv2.GaussianBlur(AlignedGray, (7, 7), 0)
    # cv2.imshow('03 - Gaussian Blur', ImgBlur) # 隱藏多餘視窗

    # Sobel 邊緣強化
    SobelX = cv2.Sobel(ImgBlur, cv2.CV_64F, 1, 0, ksize=3)
    SobelY = cv2.Sobel(ImgBlur, cv2.CV_64F, 0, 1, ksize=3)
    ImgSobel = cv2.magnitude(SobelX, SobelY)
    ImgSobel = cv2.convertScaleAbs(ImgSobel)
    # cv2.imshow('04 - Sobel', ImgSobel) # 隱藏多餘視窗

    # Binarization (二值化)
    # 利用反相二值化找出深色瞳孔區塊
    _, ImgBinary = cv2.threshold(ImgBlur, 65, 255, cv2.THRESH_BINARY_INV)
    # cv2.imshow('05 - Binarization', ImgBinary) # 隱藏多餘視窗

    # Canny 邊緣偵測 (應用在模糊或二值化圖上)
    ImgCanny = cv2.Canny(ImgBlur, 50, 100)
    # cv2.imshow('06 - Canny Edge', ImgCanny) # 隱藏多餘視窗

    # Contour (輪廓處理)
    Contours, _ = cv2.findContours(ImgBinary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    ImgContours = ImgAlignedEyes.copy()
    cv2.drawContours(ImgContours, Contours, -1, (0, 255, 0), 2)
    # cv2.imshow('07 - Contours', ImgContours) # 隱藏多餘視窗

    # Hough Circle (霍夫圓變換) 尋找瞳孔
    # 我們在模糊過後的灰階圖上尋找圓形
    Circles = cv2.HoughCircles(
        ImgBlur, 
        cv2.HOUGH_GRADIENT, 
        dp=1.2, 
        minDist=15,
        param1=50, 
        param2=12, 
        minRadius=2, 
        maxRadius=int(RectHeight/2)
    )

    ImgResult = ImgAlignedEyes.copy()
    ImgOriginalResult = ImgOriginal.copy()

    LeftPupil = None
    RightPupil = None

    if Circles is not None:
        Circles = np.round(Circles[0, :]).astype("int")
        print(f"找到 {len(Circles)} 個潛在瞳孔候選。")
        
        # cv2.HoughCircles 的結果是依據偵測強度(置信度)排序的
        # 我們以此強度順序，將畫面分為左右兩半，各自找出最強的圓作為瞳孔
        for c in Circles:
            # 判斷圓心 X 座標是否在畫面左半邊 (左眼區域) 或右半邊 (右眼區域)
            if c[0] < RectWidth / 2 and LeftPupil is None:
                LeftPupil = c
            elif c[0] >= RectWidth / 2 and RightPupil is None:
                RightPupil = c
                
            if LeftPupil is not None and RightPupil is not None:
                break
    else:
        print("Hough 變換沒有找到特徵圓。")

    if LeftPupil is None or RightPupil is None:
        print("無法從霍夫圓中辨識出雙眼，嘗試使用影像切割中心作為預估點。")
        LeftPupil = [int(RectWidth * 0.25), int(RectHeight / 2), 10]
        RightPupil = [int(RectWidth * 0.75), int(RectHeight / 2), 10]

    if LeftPupil is not None and RightPupil is not None:
        # 在透視變換圖上畫圓 (瞳孔與圓心)
        for (px, py, pr) in [LeftPupil, RightPupil]:
            cv2.circle(ImgResult, (px, py), pr, (0, 255, 255), 2) # 黃色瞳孔輪廓
            cv2.circle(ImgResult, (px, py), 2, (0, 0, 255), 3)   # 紅色圓心

        # 將找出的透視瞳孔座標轉回原始圖像座標，以符合 "圈出原圖的瞳孔與計算中心距離" 需求
        PerspMatInv = np.linalg.inv(PerspMat)
        
        def TransformPoint(pt, mtx):
            src = np.array([pt[0], pt[1], 1.0], dtype=np.float32)
            dst = mtx @ src
            return (int(dst[0]/dst[2]), int(dst[1]/dst[2]))

        OrigPupilLeft = TransformPoint((LeftPupil[0], LeftPupil[1]), PerspMatInv)
        OrigPupilRight = TransformPoint((RightPupil[0], RightPupil[1]), PerspMatInv)
        
        # 畫在原圖上
        cv2.circle(ImgOriginalResult, OrigPupilLeft, LeftPupil[2], (0, 255, 255), 2)
        cv2.circle(ImgOriginalResult, OrigPupilLeft, 2, (0, 0, 255), 3)
        
        cv2.circle(ImgOriginalResult, OrigPupilRight, RightPupil[2], (0, 255, 255), 2)
        cv2.circle(ImgOriginalResult, OrigPupilRight, 2, (0, 0, 255), 3)

        # 連線與計算距離
        cv2.line(ImgOriginalResult, OrigPupilLeft, OrigPupilRight, (255, 0, 0), 2)
        # 題目要求瞳孔中心距離
        PupilDistance = math.dist(OrigPupilLeft, OrigPupilRight)
        cv2.putText(ImgOriginalResult, f"Pupil Dist: {PupilDistance:.2f} px", 
                    (OrigPupilLeft[0], OrigPupilLeft[1] - 20), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        print(f"左右瞳孔中心距離為: {PupilDistance:.2f} 像素")

    cv2.imshow('08 - Aligned Result', ImgResult)
    cv2.imshow('09 - Final Result (Pupil Detection)', ImgOriginalResult)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == '__main__':
    FindPupils()
