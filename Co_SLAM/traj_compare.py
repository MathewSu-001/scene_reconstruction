import numpy as np
from scipy.spatial.transform import Rotation as R
import matplotlib.pyplot as plt

def load_tum_poses(path):
    poses = []
    with open(path, 'r') as f:
        for line in f:
            if not line.strip():
                continue
            t, tx, ty, tz, qx, qy, qz, qw = map(float, line.strip().split())

            rot = R.from_quat([qx, qy, qz, qw]).as_matrix()

            T = np.eye(4)
            T[:3, :3] = rot
            T[:3, 3] = [tx, ty, tz]
            Rx_neg_90 = np.array([
                [1,  0,  0, 0],
                [0,  0,  1, 0],
                [0, -1,  0, 0],
                [0,  0,  0, 1]
            ])
            T[:3, 1] *= -1
            T[:3, 2] *= -1
            T = Rx_neg_90 @ T

            poses.append(T)
    return np.array(poses)

def load_ipad_poses(path):
    poses = []
    with open(path, 'r') as f:
        for line in f:
            if not line.strip():
                continue
            t, tx, ty, tz, qx, qy, qz, qw = map(float, line.strip().split())

            rot = R.from_quat([qx, qy, qz, qw]).as_matrix()

            T = np.eye(4)
            T[:3, :3] = rot
            T[:3, 3] = [tx, ty, tz]
            Rx_neg_90 = np.array([
                [1,  0,  0, 0],
                [0,  0, -1, 0],
                [0,  1,  0, 0],
                [0,  0,  0, 1]
            ])
            T = Rx_neg_90 @ T

            poses.append(T)
    return np.array(poses)

def transform_poses(poses, T):
    return np.array([T @ p for p in poses])


if __name__ == '__main__':
    
    poses1 = load_tum_poses("output/ORB2/2f_outside/2f2/demo/groundtruth.txt")
    poses2 = load_ipad_poses("output/ORB2/2f_outside/2fout_ipad/demo/groundtruth.txt")
    poses3 = load_tum_poses("output/ORB2/2f_combine/demo/groundtruth.txt")


    T_translate3 = np.eye(4)
    T_translate3[:3, 3] = [-2.5, 1.0, -0.0]
    poses3 = transform_poses(poses3, T_translate3)
    

    # 從 4x4 pose 矩陣中取出 XY
    xy1 = np.array([[p[0, 3], p[1, 3]] for p in poses1])
    xy2 = np.array([[p[0, 3], p[1, 3]] for p in poses2])
    xy3 = np.array([[p[0, 3], p[1, 3]] for p in poses3])

    # 畫 XY 軌跡
    plt.figure()
    plt.plot(xy1[:, 0], xy1[:, 1], linewidth=3, label='ORB-SLAM3 Trajectory', color='blue')
    plt.plot(xy2[:, 0], xy2[:, 1], linewidth=3, label='NeRFCapture Trajectory', color='red')
    plt.plot(xy3[:, 0], xy3[:, 1], linewidth=3, label='ORB-SLAM3 (Optimized Path)', color='green')

    plt.scatter(xy1[0, 0], xy1[0, 1], c='blue', marker='o', s=200, label='Start 1')
    plt.scatter(xy1[-1, 0], xy1[-1, 1], c='blue', marker='x', s=200, label='End 1')

    # NeRFCapture 軌跡
    plt.scatter(xy2[0, 0], xy2[0, 1], c='red', marker='o', s=200, label='Start 2')
    plt.scatter(xy2[-1, 0], xy2[-1, 1], c='red', marker='x', s=200, label='End 2')

    plt.scatter(xy3[0, 0], xy3[0, 1], c='green', marker='o', s=200, label='Start 3')
    plt.scatter(xy3[-1, 0], xy3[-1, 1], c='green', marker='x', s=200, label='End 3')

    plt.xlabel('X Position (m)', fontsize=14)
    plt.ylabel('Y Position (m)', fontsize=14)
    plt.title('Trajectory Comparison: ORB-SLAM3 vs NeRFCapture', fontsize=18)
    plt.legend(fontsize=14)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.grid(True)
    plt.axis('equal')
    plt.show()

