import cv2
import numpy as np
import os
import glob
from scipy.spatial.transform import Rotation as R_scipy # 用於四元數和旋轉矩陣轉換
import time

def read_groundtruth(filepath):
    """
    讀取 groundtruth.txt 文件。
    格式假定為: timestamp tx ty tz qx qy qz qw (或其他類似格式，忽略 timestamp)
    或者直接是 tx ty tz qx qy qz qw
    返回: 一個列表，每個元素是 (translation, quaternion) 的元組。
    """
    poses = []
    try:
        with open(filepath, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'): # 跳過空行或註釋行
                    continue
                parts = line.split()
                # 假設格式為 tx ty tz qx qy qz qw (7個值)
                if len(parts) == 7:
                    t = np.array([float(p) for p in parts[0:3]])
                    q = np.array([float(p) for p in parts[3:7]]) # qx, qy, qz, qw
                    poses.append((t, q))
                # 假設格式為 timestamp tx ty tz qx qy qz qw (8個值)
                elif len(parts) == 8:
                    t = np.array([float(p) for p in parts[1:4]])
                    q = np.array([float(p) for p in parts[4:8]]) # qx, qy, qz, qw
                    poses.append((t, q))
                else:
                    print(f"警告: 無法解析行 '{line}'，格式不符。")
    except FileNotFoundError:
        print(f"錯誤: 找不到 groundtruth 文件 '{filepath}'")
        return None
    except Exception as e:
        print(f"讀取 groundtruth 文件時發生錯誤: {e}")
        return None
    return poses

def quat_to_matrix(quat):
    """將 [qx, qy, qz, qw] 四元數轉換為 3x3 旋轉矩陣"""
    try:
        # scipy 需要 [x, y, z, w] 順序
        return R_scipy.from_quat(quat).as_matrix()
    except Exception as e:
        print(f"四元數轉換錯誤: {e}, quat={quat}")
        return np.eye(3) # 返回單位矩陣作為備份

def rt_to_matrix(R, t):
    """將 3x3 旋轉矩陣 R 和 3x1 平移向量 t 合併為 4x4 齊次變換矩陣"""
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t.flatten() # 確保 t 是一維的
    return T

def matrix_to_rt(T):
    """從 4x4 齊次變換矩陣 T 中提取 R 和 t"""
    R = T[:3, :3]
    t = T[:3, 3].reshape(3, 1)
    return R, t

def calculate_pose_error(t_est, R_est, t_gt, R_gt):
    """計算平移和旋轉誤差"""
    # 平移誤差 (歐幾里得距離)
    trans_error = np.linalg.norm(t_est - t_gt)

    # 旋轉誤差 (相對旋轉的角度)
    R_rel = R_est @ R_gt.T
    # 計算旋轉角度 (弧度)
    trace = np.trace(R_rel)
    # 避免數值問題，將 trace 限制在 [-1, 3] 範圍內
    trace = np.clip(trace, -1.0, 3.0)
    rot_error_rad = np.arccos((trace - 1.0) / 2.0)
    # 轉換為角度
    rot_error_deg = np.degrees(rot_error_rad)

    return trans_error, rot_error_deg

# --- 主要參數設定 ---
# 資料夾路徑 (請根據你的實際路徑修改)
base_dir = '/home/robotic/huang/MASt3R-SLAM/CoSLAM/data/TUM/rgbd_dataset_freiburg3_long_office_household' # <--- 修改這裡
image_dir = os.path.join(base_dir, 'rgb')
gt_file = os.path.join(base_dir, 'groundtruth.txt')

# 相機內參矩陣 K (請使用你的相機參數)
K = np.array([
    [383.1, 0, 324.6],  # fx, 0, cx
    [0, 383.1, 240.1],  # 0, fy, cy
    [0, 0, 1]
    ])

# SIFT 和 FLANN 參數
sift = cv2.SIFT_create(nfeatures=800)
FLANN_INDEX_KDTREE = 1
index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
search_params = dict(checks=50)
flann = cv2.FlannBasedMatcher(index_params, search_params)
LOWE_RATIO = 0.7 # Lowe's ratio test 閾值

# --- 開始處理 ---

# 1. 讀取 Ground Truth
groundtruth_poses = read_groundtruth(gt_file)
if groundtruth_poses is None:
    exit()

# 2. 獲取並排序影像文件
image_files = sorted(glob.glob(os.path.join(image_dir, '*.png')))
if not image_files:
    print(f"錯誤: 在 '{image_dir}' 中找不到 .png 影像")
    exit()

if len(image_files) != len(groundtruth_poses):
    print(f"警告: 影像數量 ({len(image_files)}) 與 groundtruth 位姿數量 ({len(groundtruth_poses)}) 不匹配！")
    min_len = min(len(image_files), len(groundtruth_poses))
    image_files = image_files[:min_len]
    groundtruth_poses = groundtruth_poses[:min_len]
    if min_len == 0:
        exit()

# 3. 初始化
# 初始世界位姿 (使用第一幀的 ground truth 作為起始點)
t_w_init = groundtruth_poses[0][0].reshape(3, 1) # 初始平移
R_w_init = quat_to_matrix(groundtruth_poses[0][1]) # 初始旋轉
T_w = rt_to_matrix(R_w_init, t_w_init) # 初始世界位姿 4x4 矩陣

print(f"Frame 0 (Initial): Est Pose = GT Pose")
print(f"  T_w = \n{T_w}")

# 載入第一張影像
img1_color = cv2.imread(image_files[0])
if img1_color is None:
    print(f"錯誤: 無法讀取第一張影像 '{image_files[0]}'")
    exit()
img1 = cv2.cvtColor(img1_color, cv2.COLOR_BGR2GRAY)

total_trans_error = 0.0
total_rot_error = 0.0
valid_frames = 0

# 4. 迭代處理影像對
for i in range(1, len(image_files)):
    # time.sleep(0.5)
    print(f"\n--- Processing Frame {i} ---")
    img2_color = cv2.imread(image_files[i])
    if img2_color is None:
        print(f"警告: 無法讀取影像 '{image_files[i]}', 跳過此幀。")
        img1 = None # 標記 img1 無效，下一輪需要重新讀取
        continue

    if img1 is None: # 如果上一幀讀取失敗，重新讀取 img1
        img1_color_prev = cv2.imread(image_files[i-1])
        if img1_color_prev is None:
             print(f"警告: 無法讀取前一幀影像 '{image_files[i-1]}', 無法計算相對位姿，跳過此幀。")
             continue
        img1 = cv2.cvtColor(img1_color_prev, cv2.COLOR_BGR2GRAY)


    img2 = cv2.cvtColor(img2_color, cv2.COLOR_BGR2GRAY)

    # Step 1: 特徵點偵測與描述
    kp1, des1 = sift.detectAndCompute(img1, None)
    kp2, des2 = sift.detectAndCompute(img2, None)

    # Step 2: 特徵點匹配 (FLANN + Lowe's ratio test)
    matches = flann.knnMatch(des1, des2, k=2)

    good_matches = []
    pts1 = []
    pts2 = []
    if matches is not None: # 檢查 matches 是否為 None
        for pair in matches:
            if len(pair) == 2: # 確保有兩個鄰居
                m, n = pair
                if m.distance < LOWE_RATIO * n.distance:
                    good_matches.append(m)
                    # 檢查索引是否有效
                    if m.queryIdx < len(kp1) and m.trainIdx < len(kp2):
                        pts1.append(kp1[m.queryIdx].pt)
                        pts2.append(kp2[m.trainIdx].pt)
                    else:
                        print(f"警告: 無效的 keypoint 索引 (queryIdx={m.queryIdx}, trainIdx={m.trainIdx})")

    MIN_MATCH_COUNT = 10 # 移到這裡，因為後面會用到
    if len(good_matches) < MIN_MATCH_COUNT:
        print(f"良好匹配點不足 ({len(good_matches)} < {MIN_MATCH_COUNT})，跳過此幀。")
        img1 = img2.copy() # 更新 img1
        img1_color = img2_color.copy()
        continue


    MAX_MATCHES = 500   # 你可以自己設定，比如只用前500個好匹配
    if len(good_matches) > MAX_MATCHES:
        # 根據匹配距離排序（距離小表示匹配好）
        sorted_matches_idx = np.argsort([m.distance for m in good_matches])
        good_matches = [good_matches[i] for i in sorted_matches_idx[:MAX_MATCHES]]
        pts1 = [pts1[i] for i in sorted_matches_idx[:MAX_MATCHES]]
        pts2 = [pts2[i] for i in sorted_matches_idx[:MAX_MATCHES]]

    pts1 = np.array(pts1, dtype=np.float32)
    pts2 = np.array(pts2, dtype=np.float32)

    if len(pts1) >= 8: # 至少需要 8 個點來計算 Fundamental Matrix
        # Step 3: RANSAC 找 Fundamental Matrix
        F, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC)

        if F is None or F.shape != (3, 3) or mask is None:
            print("Warning: F is invalid, skip this frame.")
            img1 = img2.copy() # 更新 img1
            img1_color = img2_color.copy()
            continue

        # 只保留 inliers
        pts1_inliers = pts1[mask.ravel() == 1]
        pts2_inliers = pts2[mask.ravel() == 1]

        if len(pts1_inliers) < MIN_MATCH_COUNT: # 檢查 inlier 數量
            print(f"Inlier 數量不足 ({len(pts1_inliers)} < {MIN_MATCH_COUNT})，跳過此幀。")
            img1 = img2.copy() # 更新 img1
            img1_color = img2_color.copy()
            continue

        # Step 4: 計算 Essential Matrix
        E = K.T @ F @ K

        # Step 5: recoverPose 求相對 R, t
        # recoverPose 返回從 pts1 到 pts2 的變換 (T_c2_c1)
        _, R_rel, t_rel, mask_pose = cv2.recoverPose(E, pts1_inliers, pts2_inliers, K)

        if R_rel is None or t_rel is None:
             print("recoverPose 失敗，跳過此幀。")
             img1 = img2.copy() # 更新 img1
             img1_color = img2_color.copy()
             continue

        # --- 修改：使用 4x4 矩陣累積位姿 ---
        # Step 6: 將相對位姿 (R_rel, t_rel) 轉換為 4x4 矩陣 T_rel
        # T_rel 代表從 camera (n-1) 到 camera n 的變換 (T_cn_c(n-1))
        T_rel = rt_to_matrix(R_rel, t_rel)

        # Step 7: 累積世界位姿
        # T_w_new = T_w_prev @ T_rel
        T_w = T_w @ T_rel

        # 從更新後的 T_w 提取 R_w 和 t_w 以便計算誤差
        R_w, t_w = matrix_to_rt(T_w)
        # --- 修改結束 ---

        # Step 8: 獲取當前幀的 Ground Truth
        t_gt = groundtruth_poses[i][0].reshape(3, 1)
        R_gt = quat_to_matrix(groundtruth_poses[i][1])

        # Step 9: 計算並輸出誤差
        # 注意：這裡的 t_w 是從 4x4 矩陣提取的，不需要再 reshape
        trans_err, rot_err = calculate_pose_error(t_w, R_w, t_gt, R_gt)
        print(f"  Est t = {t_w.flatten()}")
        # print(f"  Est R = \n{R_w}")
        print(f"  GT  t = {t_gt.flatten()}")
        # print(f"  GT  R = \n{R_gt}")
        print(f"  Translation Error: {trans_err:.4f} meters") # 注意尺度問題
        print(f"  Rotation Error: {rot_err:.4f} degrees")

        total_trans_error += trans_err
        total_rot_error += rot_err
        valid_frames += 1

        # 調整視窗大小以便並排顯示 (可選)
        display_width = 640
        display_height = 480

        img1_display = cv2.resize(img1_color, (display_width, display_height))
        img2_display = cv2.resize(img2_color, (display_width, display_height))

        # 將兩張圖片水平合併成一張大圖顯示
        cv2.imshow('Previous Frame (img1)', img1_display)
        cv2.imshow('Current Frame (img2)', img2_display)

        # (可選) 顯示匹配結果
        # img_matches = cv2.drawMatches(img1_color, kp1, img2_color, kp2,
        #                              [m for m, inlier in zip(good_matches, mask.ravel()) if inlier],
        #                              None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        # cv2.imshow('Matches', img_matches)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    else: # 如果 pts1 數量不足 8
        print(f"匹配點不足 ({len(pts1)} < 8)，無法計算 Fundamental Matrix，跳過此幀。")
        # 仍然需要更新 img1 以便下一輪迭代
        img1 = img2.copy()
        img1_color = img2_color.copy()
        continue # 跳到下一個迴圈

    # 更新 img1 以進行下一輪
    img1 = img2.copy()
    img1_color = img2_color.copy() # 如果需要顯示匹配，也需要更新彩色圖

# --- 結束處理 ---
cv2.destroyAllWindows()

# 計算平均誤差
if valid_frames > 0:
    avg_trans_error = total_trans_error / valid_frames
    avg_rot_error = total_rot_error / valid_frames
    print("\n--- 總結 ---")
    print(f"共處理有效幀數: {valid_frames}")
    print(f"平均平移誤差 (ATE): {avg_trans_error:.4f} meters") # 提醒：這個 ATE 受尺度影響
    print(f"平均旋轉誤差: {avg_rot_error:.4f} degrees")
else:
    print("\n沒有成功處理任何幀。")
