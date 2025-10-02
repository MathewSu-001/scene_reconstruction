# # # 打開 rgb.txt 進行讀取
# with open('data/TUM/2f/rgb.txt', 'r') as rgb_file:
#     lines = rgb_file.readlines()
# print("Read lines:", lines)  # 這將顯示讀取的內容


# # 創建並打開 groundtruth.txt 進行寫入
# with open('data/TUM/2f/groundtruth.txt', 'w') as gt_file:
#     for line in lines:
#         # 分割每行，獲取 timestamp 部分
#         timestamp, filename = line.split()
        
#         # 追加 7 個零到 timestamp
#         groundtruth_timestamp = f"{timestamp} 0 0 0 0 0 0 1"  # 在 timestamp 後加上 7 個零
        
#         # 寫入新的 groundtruth.txt 文件
#         gt_file.write(f"{groundtruth_timestamp}\n")

import os
import re

def alphanum_key(s):
    """
    將字串轉換為字串和數字塊的列表，用於自然排序。
    "z23a" -> ["z", 23, "a"]
    """
    return [int(x) if x.isdigit() else x for x in re.split('([0-9]+)', s)]

def generate_file_list(base_dir, image_subdir, output_filename, image_extensions=('.png', '.jpg', '.jpeg')):
    """
    生成包含影像檔案名稱和其相對路徑的文字檔案。

    參數:
    base_dir (str): 主資料夾路徑 (例如 'data/TUM/3f/')。
    image_subdir (str): 包含影像的子資料夾名稱 (例如 'rgb' 或 'depth')。
    output_filename (str): 輸出的文字檔案名稱 (例如 'rgb.txt')。
    image_extensions (tuple): 可接受的影像副檔名。
    """
    image_folder_path = os.path.join(base_dir, image_subdir)
    output_file_path = os.path.join(base_dir, output_filename)

    if not os.path.isdir(image_folder_path):
        print(f"錯誤：找不到影像資料夾 '{image_folder_path}'")
        return

    try:
        # 獲取資料夾中所有符合副檔名的檔案
        image_files = [f for f in os.listdir(image_folder_path) if f.lower().endswith(image_extensions)]
        # 使用自然排序對檔案名稱進行排序
        image_files.sort(key=alphanum_key)

        with open(output_file_path, 'w') as f_out:
            for filename in image_files:
                # 創建相對於 base_dir 的路徑
                # 在 Windows 上 os.path.join 可能使用反斜線，但通常在這些列表檔案中，正斜線更通用
                filename_no_ext = os.path.splitext(filename)[0]
                relative_path = os.path.join(image_subdir, filename).replace("\\", "/")
                f_out.write(f"{filename_no_ext} {relative_path}\n")
        print(f"成功生成檔案列表：'{output_file_path}'，包含 {len(image_files)} 個項目。")

    except Exception as e:
        print(f"生成檔案列表 '{output_file_path}' 時發生錯誤：{e}")

if __name__ == '__main__':
    # --- 請修改以下路徑 ---
    # 主資料夾路徑，rgb.txt 和 depth.txt 將會生成在這裡
    # rgb 和 depth 影像應該分別存放在 base_data_directory 下的 'rgb' 和 'depth' 子資料夾中
    base_data_directory = 'data/ORB2/42101'  # 例如： 'data/TUM/rgbd_dataset_freiburg1_xyz'

    # 確保主資料夾存在
    if not os.path.isdir(base_data_directory):
        print(f"錯誤：主資料夾 '{base_data_directory}' 不存在。請先創建它或修改路徑。")
        # 或者，如果需要，可以嘗試創建它：
        # try:
        #     os.makedirs(base_data_directory, exist_ok=True)
        #     print(f"已創建主資料夾：'{base_data_directory}'")
        # except OSError as e:
        #     print(f"創建主資料夾 '{base_data_directory}' 失敗：{e}")
        #     exit()
    else:
        # 生成 rgb.txt
        generate_file_list(
            base_dir=base_data_directory,
            image_subdir='rgb',
            output_filename='rgb.txt'
        )

        # 生成 depth.txt
        generate_file_list(
            base_dir=base_data_directory,
            image_subdir='depth',
            output_filename='depth.txt'
        )

        print("\n處理完成。")

