# app_three_columns.py
# 單一 PyQt5 視窗，三等分佈局（全部放在 MainWindow 一個類別內）
# 左：資料集前處理；中：NeRF 設定檔產生；右：操作按鈕（訓練／最終結果＋狀態輸出框）

import os
import sys
import textwrap
import shutil
from PyQt5.QtCore import QProcess, QProcessEnvironment
from PyQt5 import QtWidgets
from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QComboBox, QCheckBox, QSpinBox, QTextEdit, QLineEdit, QMessageBox, QSizePolicy
)

os.environ["QT_IM_MODULE"] = "qtvirtualkeyboard"
os.environ["QT_QPA_PLATFORM"] = "xcb"

class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("3D Scene Reconstruction")
        self.resize(640, 240)
        # === 三欄容器 ===
        container = QWidget()
        hbox = QHBoxLayout(container)

        # ----------------------
        # 左欄：資料集前處理
        # ----------------------
        left = QVBoxLayout()
        title_left = QLabel('Data Processing')
        title_left.setStyleSheet("font-weight: bold; font-size: 16px;")
        left.addWidget(title_left)

        # 共用 Scene Name
        self.scene_label = QLabel('Scene Name:')
        self.scene_input = QLineEdit("default_scene")
        left.addWidget(self.scene_label)
        left.addWidget(self.scene_input)

        # 裝置選擇
        self.dataset_label = QLabel('Select Device:')
        self.dataset_combo = QComboBox()
        self.dataset_combo.addItems(['D435i'])

        # 每 N 張保留一張
        self.frame_spinbox = QSpinBox()
        self.frame_spinbox.setMinimum(1)
        self.frame_spinbox.setValue(1)

        # Keyframe
        self.keyframe_checkbox = QCheckBox('Using Keyframes')
        self.keyframe_checkbox.setChecked(True)

        left.addWidget(self.dataset_label)
        left.addWidget(self.dataset_combo)
        left.addWidget(QLabel('Save 1 every N frames:'))
        left.addWidget(self.frame_spinbox)
        left.addWidget(self.keyframe_checkbox)

        # ----------------------
        # 中欄：CoSLAM 設定檔產生（共用 scene_input）
        # ----------------------
        mid = QVBoxLayout()
        header_mid = QLabel("CoSLAM Config Generation")
        header_mid.setStyleSheet("font-weight: bold; font-size: 16px;")
        mid.addWidget(header_mid)

        # 影像尺寸
        mid.addWidget(QLabel("Image Width:"))
        self.width_input = QLineEdit("640")
        mid.addWidget(self.width_input)

        mid.addWidget(QLabel("Image Height:"))
        self.height_input = QLineEdit("480")
        mid.addWidget(self.height_input)

        # 選項
        self.viz_checkbox = QCheckBox("Visualize Camera Trajectory")
        self.viz_checkbox.setChecked(True)
        mid.addWidget(self.viz_checkbox)

        self.orb_checkbox = QCheckBox("Use ORB Poses")
        self.orb_checkbox.setChecked(True)
        mid.addWidget(self.orb_checkbox)

        # 產生設定檔按鈕
        self.generate_button = QPushButton("Generate config file")
        self.generate_button.clicked.connect(self.generate_config)
        mid.addWidget(self.generate_button)

        # ----------------------
        # 右欄：操作（訓練／最終結果＋狀態輸出框）
        # ----------------------
        right = QVBoxLayout()
        header_right = QLabel("Process")
        header_right.setStyleSheet("font-weight: bold; font-size: 16px;")
        right.addWidget(header_right)

        self.btn_orb = QPushButton("Executing ORB-SLAM3 (D435i)")
        self.btn_orb.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        right.addWidget(self.btn_orb)

        self.btn_train = QPushButton("Training")
        self.btn_result = QPushButton("Final Result")
        self.btn_train.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.btn_result.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        right.addWidget(self.btn_train)
        right.addWidget(self.btn_result)
        right.addStretch(1)

        # 狀態輸出框移到右邊最下方
        right.addWidget(QLabel('Status:'))
        self.status_box = QTextEdit()
        self.status_box.setReadOnly(True)
        right.addWidget(self.status_box)

        self.btn_orb.clicked.connect(self.on_orb_clicked) # 啟動 ORBSLAM3
        self.btn_train.clicked.connect(self.on_train_clicked) # 啟動 CoSLAM
        self.btn_result.clicked.connect(self.on_final_clicked) # 3D 結果呈現

        # 佈局加入三欄
        hbox.addLayout(left)
        hbox.addLayout(mid)
        hbox.addLayout(right)
        hbox.setStretch(0, 1)
        hbox.setStretch(1, 1)
        hbox.setStretch(2, 1)

        self.setCentralWidget(container)
    
    # =========================
    # 事件：產生 Co-SLAM 設定檔
    # =========================
    def generate_config(self):
        scene_name = self.scene_input.text().strip()
        if not scene_name:
            scene_name = "default_scene"

        width = int(self.width_input.text().strip())
        height = int(self.height_input.text().strip())

        # ----------------------
        # 確認有該場景才生成 config
        # ----------------------
        data_dir = f"./Co_SLAM/data/{scene_name}"
        if not os.path.exists(data_dir):
            self.status_box.append(f"❌ 找不到場景資料夾: {data_dir}")
            return  # 直接停止，不生成 config

        config_text = textwrap.dedent(f"""
inherit_from: configs/Tum/tum.yaml

mapping:
    bound: [[-1.,5.],[-1.,5.],[-2.,2.]]
    marching_cubes_bound: [[-1.,5.],[-1.,5.],[-2.,2.]]
    map_every: {self.frame_spinbox.value()}
    keyframe_every: {self.frame_spinbox.value()}

data:
    datadir: data/{scene_name}
    trainskip: 1
    output: output/{scene_name}
    exp_name: demo

grid:
    hash_size: 16
    oneGrid: False

cam:  # intrinsic is different per scene in TUM, this cam does not have distortion
    H: {height}
    W: {width}
    fx: 383.1
    fy: 383.1
    cx: 324.6
    cy: 240.1
    crop_edge: 8
    crop_size: [384,512]
    png_depth_scale: 1000.
    near: 0
    far: 5
""")
        save_path = f"./Co_SLAM/configs/Tum/{scene_name}.yaml"
        if os.path.exists(save_path):
            self.status_box.append(f"⚠️ Config 已存在，跳過生成: {save_path}")
        else:
            try:
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                with open(save_path, "w") as f:
                    f.write(config_text)
                self.status_box.append(f"✅ Config saved to: {save_path}")
            except Exception as e:
                self.status_box.append(f"❌ 發生錯誤：{e}")

    # =========================
    # 事件：執行訓練／最終結果
    # =========================
    def _wire_process_to_statusbox(self, proc: QProcess, prefix: str):
        """將 QProcess 的輸出串到 status_box，並處理結束訊息。"""
        # 串接輸出
        def _append_output():
            data = proc.readAll().data().decode(errors="ignore")
            if data:
                self.status_box.append(data.rstrip())

        proc.readyRead.connect(_append_output)

        # 結束訊息
        def _on_finished(code, status):
            self.status_box.append(f"🟡 {prefix} 結束（code={code}, status={status}).")

        proc.finished.connect(_on_finished)
    
    def on_orb_clicked(self):
        exec_path = "./ORB_SLAM3/Examples/RGB-D/rgbd_realsense_D435i"
        vocab     = "./ORB_SLAM3/Vocabulary/ORBvoc.txt"
        yaml      = "./ORB_SLAM3/Examples/RGB-D/RealSense_D435i.yaml"

        # 基本檢查
        for p in (exec_path, vocab, yaml):
            if not os.path.exists(p):
                self.status_box.append(f"❌ 找不到：{p}")
                return

        # 準備乾淨環境（避免載到 /snap/core20/... 的 libc/pthread）
        keep_keys = {
            "PATH", "HOME", "LANG", "LC_ALL",
            "DISPLAY", "WAYLAND_DISPLAY", "XDG_RUNTIME_DIR", "XAUTHORITY",
        }
        env = QProcessEnvironment.systemEnvironment()
        clean_env = QProcessEnvironment()
        # 先保留必要的 key
        for key in keep_keys:
            if env.contains(key):
                clean_env.insert(key, env.value(key))
        # 也帶入常見 PATH（避免 PATH 不完整）
        if not clean_env.contains("PATH"):
            clean_env.insert("PATH", "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin")

        # 指定工作目錄到專案根（或用絕對路徑）
        workdir = os.path.abspath(".")

        # 啟動 QProcess
        self.orb_proc = QProcess(self)
        self.orb_proc.setProcessEnvironment(clean_env)
        self.orb_proc.setWorkingDirectory(workdir)
        # 合併 stderr -> stdout，方便一起讀
        self.orb_proc.setProcessChannelMode(QProcess.MergedChannels)

        # 串接輸出到 UI
        def _append_output():
            data = self.orb_proc.readAll().data().decode(errors="ignore")
            if data:
                self.status_box.append(data.rstrip())

        self.orb_proc.readyRead.connect(_append_output)

        def _on_finished(code, status):
            self.status_box.append(f"🟡 ORB-SLAM3 結束（code={code}, status={status}).")

            scene_name = self.scene_input.text().strip()
            orb_output_dir = os.path.abspath("./output")    # ORB-SLAM3 輸出資料夾
            coslam_data_dir = os.path.abspath(f"./Co_SLAM/data/{scene_name}")  # 目標資料夾

            try:
                os.makedirs(coslam_data_dir, exist_ok=True)

                # 1️⃣ 複製資料夾裡的所有內容
                if os.path.exists(orb_output_dir):
                    for item in os.listdir(orb_output_dir):
                        s = os.path.join(orb_output_dir, item)
                        d = os.path.join(coslam_data_dir, item)
                        if os.path.isdir(s):
                            if os.path.exists(d):
                                shutil.rmtree(d)
                            shutil.copytree(s, d)
                        else:
                            shutil.copy2(s, d)
                    self.status_box.append(f"📂 ORB-SLAM3 output 已複製到 CoSLAM/data/")

                # 2️⃣ 處理 KeyFrameTrajectory.txt 改名為 groundtruth.txt
                keyframe_file = "./KeyFrameTrajectory.txt"
                if os.path.exists(keyframe_file):
                    dest_gt = os.path.join(coslam_data_dir, "groundtruth.txt")
                    shutil.copy2(keyframe_file, dest_gt)
                    self.status_box.append("✏️ KeyFrameTrajectory.txt 已複製並改名為 groundtruth.txt")
                else:
                    self.status_box.append("⚠️ 找不到 KeyFrameTrajectory.txt")

            except Exception as e:
                self.status_box.append(f"❌ 複製 ORB-SLAM3 output 失敗: {e}")

        self.orb_proc.finished.connect(_on_finished)

        # 執行
        self.orb_proc.start(exec_path, [vocab, yaml])

        if not self.orb_proc.waitForStarted(3000):
            self.status_box.append("❌ 無法啟動 ORB-SLAM3，可疑是權限或路徑問題。")
        else:
            self.status_box.append("🚀 以乾淨環境啟動 ORB-SLAM3（D435i），輸出如下：")
    
    def on_train_clicked(self):
        try:
            # 以 CoSLAM 為工作目錄，使用 python -u 讓輸出不被緩衝
            self.train_proc = QProcess(self)
            self.train_proc.setProcessChannelMode(QProcess.MergedChannels)
            self.train_proc.setWorkingDirectory(os.path.abspath("./Co_SLAM"))

            # （可選）清理環境變數，減少干擾；這段可留可不留
            keep_keys = {
                "PATH", "HOME", "LANG", "LC_ALL",
                "DISPLAY", "WAYLAND_DISPLAY", "XDG_RUNTIME_DIR", "XAUTHORITY",
            }
            env = QProcessEnvironment.systemEnvironment()
            clean_env = QProcessEnvironment()
            for key in keep_keys:
                if env.contains(key):
                    clean_env.insert(key, env.value(key))
            if not clean_env.contains("PATH"):
                clean_env.insert("PATH", "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin")
            self.train_proc.setProcessEnvironment(clean_env)

            self._wire_process_to_statusbox(self.train_proc, "訓練")

            # 開始執行
            self.status_box.append("🚀 開始訓練（即時輸出如下）：")
            # 注意：使用 python -u 以非緩衝輸出；相對路徑以 setWorkingDirectory 為準
            scene_name = self.scene_input.text().strip()
            self.train_proc.start(
                "python",
                ["-u", "coslam.py", "--config", f"configs/Tum/{scene_name}.yaml"]
            )

            if not self.train_proc.waitForStarted(3000):
                self.status_box.append("❌ 無法啟動訓練程序，請檢查 Python 與路徑。")

        except Exception as e:
            QMessageBox.critical(self, "錯誤", f"執行失敗：{e}")

    def on_final_clicked(self):
        try:
            self.final_proc = QProcess(self)
            self.final_proc.setProcessChannelMode(QProcess.MergedChannels)
            self.final_proc.setWorkingDirectory(os.path.abspath("./Co_SLAM"))

            scene_name = self.scene_input.text().strip()
            pose_dir = f"data/{scene_name}/groundtruth.txt"
            mesh_dir = f"output/{scene_name}/demo/mesh_final.ply"

            # 同步複用乾淨環境（可選）
            keep_keys = {
                "PATH", "HOME", "LANG", "LC_ALL",
                "DISPLAY", "WAYLAND_DISPLAY", "XDG_RUNTIME_DIR", "XAUTHORITY",
            }
            env = QProcessEnvironment.systemEnvironment()
            clean_env = QProcessEnvironment()
            for key in keep_keys:
                if env.contains(key):
                    clean_env.insert(key, env.value(key))
            if not clean_env.contains("PATH"):
                clean_env.insert("PATH", "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin")
            self.final_proc.setProcessEnvironment(clean_env)

            self._wire_process_to_statusbox(self.final_proc, "最終結果")

            self.status_box.append("🎬 產生最終結果（即時輸出如下）：")
            self.final_proc.start(
                "python",
                ["-u", "show.py", "-mesh", mesh_dir, "-pose", pose_dir]
            )

            if not self.final_proc.waitForStarted(3000):
                self.status_box.append("❌ 無法啟動最終結果程序，請檢查 Python 與路徑。")

        except Exception as e:
            QMessageBox.critical(self, "錯誤", f"執行失敗：{e}")

    
# =========================
# 進入點
# =========================
if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
# export QT_QPA_PLATFORM_PLUGIN_PATH=/home/robotic/anaconda3/envs/orb/lib/python3.8/site-packages/PyQt5/Qt5/plugins/platforms
# export LD_LIBRARY_PATH=/home/robotic/anaconda3/envs/orb/lib:$LD_LIBRARY_PATH
