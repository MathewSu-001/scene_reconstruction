import pyrealsense2 as rs
import numpy as np
import cv2
import os
import time

# 設定影像儲存資料夾
image_folder = "data/TUM/11f/rgb"
depth_folder = "data/TUM/11f/depth"
os.makedirs(image_folder, exist_ok=True)
os.makedirs(depth_folder, exist_ok=True)

# 設定時間戳記記錄檔
color_log = "data/TUM/11f/rgb.txt"
depth_log = "data/TUM/11f/depth.txt"

# 設定 RealSense pipeline
pipeline = rs.pipeline()
config = rs.config()

# 設定 RGB 與深度解析度
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)  # 16-bit 深度
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)  # 彩色影像

# 設定錄影輸出到 .bag 檔案
output_file = "data/TUM/11f/output.bag"
config.enable_record_to_file(output_file)

# 啟動 pipeline
pipeline.start(config)

# 對齊 RGB 和深度
align_to = rs.stream.color
align = rs.align(align_to)

# **跳過前幾張影像（暖機階段）**
warmup_frames = 30  # 根據環境調整
frame_id = 0
print("開始錄影，按 'q' 退出並停止錄製...")

try:
    with open(color_log, "w") as color_file, open(depth_log, "w") as depth_file:
        while True:
            frames = pipeline.wait_for_frames()
            aligned_frames = align.process(frames)

            # 獲取對齊的影像
            depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()

            if not depth_frame or not color_frame:
                continue

            # 轉換為 NumPy 陣列
            depth_image = np.asanyarray(depth_frame.get_data())
            color_image = np.asanyarray(color_frame.get_data())

            # **跳過前幾張影像（曝光未穩定）**
            if frame_id < warmup_frames:
                frame_id += 1
                continue  # 直接跳過儲存

            # 顯示影像（視覺化用）
            cv2.imshow("Color Image", color_image)
            cv2.imshow("Depth Image (Gray)", (depth_image / depth_image.max() * 255).astype(np.uint8))  # 轉換 8-bit 顯示

            # 儲存圖片
            color_filename = os.path.join(image_folder, f"{frame_id - warmup_frames}.png")
            depth_filename = os.path.join(depth_folder, f"{frame_id - warmup_frames}.png")

            cv2.imwrite(color_filename, color_image)  # 彩色影像 (8-bit BGR)
            cv2.imwrite(depth_filename, depth_image)  # 16-bit PNG

            # 記錄 timestamp 與檔名
            color_file.write(f"{frame_id - warmup_frames} rgb/{os.path.basename(color_filename)}\n")
            depth_file.write(f"{frame_id - warmup_frames} depth/{os.path.basename(depth_filename)}\n")

            frame_id += 1

            # 按 'q' 鍵退出
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

finally:
    pipeline.stop()
    cv2.destroyAllWindows()
    print(f"錄影結束，已儲存 {frame_id - warmup_frames} 張影像")
