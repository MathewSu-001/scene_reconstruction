import cv2
import numpy as np
import pyrealsense2 as rs

# 設定 RealSense pipeline
pipeline = rs.pipeline()
config = rs.config()

# 設定 RGB
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)  # 彩色影像

# 啟動 pipeline
pipeline.start(config)

# 對齊 RGB 和深度
align_to = rs.stream.color
align = rs.align(align_to)

# 獲取第一張
frames = pipeline.wait_for_frames()
aligned_frames = align.process(frames)
color_frame = aligned_frames.get_color_frame()
img1 = np.asanyarray(color_frame.get_data())

# 初始世界位姿
R_w = np.eye(3)
t_w = np.zeros((3, 1))

# 創建軌跡圖
traj = np.zeros((600, 600, 3), dtype=np.uint8)

while True:
    frames = pipeline.wait_for_frames()
    aligned_frames = align.process(frames)

    # 獲取對齊的影像
    color_frame = aligned_frames.get_color_frame()
    img2 = np.asanyarray(color_frame.get_data())

    # 假設你知道相機內參矩陣 K
    K = np.array([
        [383.1, 0, 324.6],
        [0, 383.1, 240.1],
        [0, 0, 1]
        ])

    # Step 1: 特徵點偵測 (SIFT)
    sift = cv2.SIFT_create(nfeatures=800)
    # sift = cv2.cuda.SIFT_create(nfeatures=800) #if can use, improve to gpu
    kp1, des1 = sift.detectAndCompute(img1, None)
    kp2, des2 = sift.detectAndCompute(img2, None)

    # Step 2: 特徵點匹配 (用 FLANN-based Matcher)
    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)

    flann = cv2.FlannBasedMatcher(index_params, search_params)
    matches = flann.knnMatch(des1, des2, k=2)

    # Apply Lowe's ratio test
    good_matches = []
    pts1 = []
    pts2 = []

    for m, n in matches:
        if m.distance < 0.7 * n.distance:
            good_matches.append(m)
            pts1.append(kp1[m.queryIdx].pt)
            pts2.append(kp2[m.trainIdx].pt)

    MAX_MATCHES = 500   # 你可以自己設定，比如只用前500個好匹配
    if len(good_matches) > MAX_MATCHES:
        # 根據匹配距離排序（距離小表示匹配好）
        sorted_matches_idx = np.argsort([m.distance for m in good_matches])
        good_matches = [good_matches[i] for i in sorted_matches_idx[:MAX_MATCHES]]
        pts1 = [pts1[i] for i in sorted_matches_idx[:MAX_MATCHES]]
        pts2 = [pts2[i] for i in sorted_matches_idx[:MAX_MATCHES]]

    pts1 = np.array(pts1, dtype=np.float32)
    pts2 = np.array(pts2, dtype=np.float32)

    if len(pts1) >= 8:
        # Step 3: RANSAC 找 Fundamental Matrix
        F, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC)

        if F is None or F.shape != (3, 3):
            print("Warning: F is invalid, skip this frame.")
            img1 = img2.copy()
            continue

        # 只保留 inliers
        pts1_inliers = pts1[mask.ravel() == 1]
        pts2_inliers = pts2[mask.ravel() == 1]

        # Step 4: 用相機內參轉 Essential Matrix
        E = K.T @ F @ K

        # Step 5: recoverPose 求 R, t
        # 注意：recoverPose 會自動做 cheirality check（正向深度）
        _, R, t, mask_pose = cv2.recoverPose(E, pts1_inliers, pts2_inliers, K)

        # 更新全局 pose
        t_w = R @ t_w + t
        R_w = R @ R_w

        # 畫軌跡
        x, z = t_w[0, 0], t_w[2, 0]
        draw_x, draw_z = int(x * 50) + 300, int(z * 50) + 300
        cv2.circle(traj, (draw_x, draw_z), 2, (0, 255, 0), -1)

        # 顯示現在位置
        text = f"x={x:.2f}m z={z:.2f}m"
        cv2.putText(traj, text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

    print("Rotation R:")
    print(R)
    print("Translation t:")
    print(t)

    # 顯示
    cv2.imshow('Trajectory', traj)
    cv2.imshow('Frame', img2)

    # 更新 img1 成目前這張
    img1 = img2.copy()

    # （可選）加個小 delay 或 q鍵退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 收尾
pipeline.stop()
cv2.destroyAllWindows()