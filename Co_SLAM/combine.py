import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation as R

def load_poses_txt(path):
    poses = []
    timestamps = []
    with open(path, 'r') as f:
        for line in f:
            if not line.strip():
                continue
            # 解析 t tx ty tz qx qy qz qw
            tokens = line.strip().split()
            if len(tokens) == 8:
                t, tx, ty, tz, qx, qy, qz, qw = map(float, tokens)
            else:
                # 如果沒有時間戳，改用 tx ty tz qx qy qz qw
                tx, ty, tz, qx, qy, qz, qw = map(float, tokens)
                t = 0.0
            timestamps.append(t)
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
    return np.array(poses), np.array(timestamps)

def pose_inverse(T):
    R_mat = T[:3, :3]
    t = T[:3, 3]
    R_inv = R_mat.T
    t_inv = -R_inv @ t
    T_inv = np.eye(4)
    T_inv[:3, :3] = R_inv
    T_inv[:3, 3] = t_inv
    return T_inv

def transform_poses(poses, T):
    return np.array([T @ p for p in poses])

def create_trajectory_lines(poses):
    points = [p[:3, 3] for p in poses]
    lines = [[i, i+1] for i in range(len(points)-1)]
    line_set = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(points),
        lines=o3d.utility.Vector2iVector(lines)
    )
    line_set.paint_uniform_color([0, 1, 0])  # 綠色軌跡線
    return line_set

def save_poses_txt(path, poses, timestamps):
    Rx_neg_90 = np.array([
        [1,  0,  0, 0],
        [0,  0,  1, 0],
        [0, -1,  0, 0],
        [0,  0,  0, 1]
    ])
    Rx_neg_90_inv = np.linalg.inv(Rx_neg_90)

    with open(path, 'w') as f:
        for T, t in zip(poses, timestamps):
            # 逆回原始座標系
            T_inv_transform = Rx_neg_90_inv @ T.copy()
            T_inv_transform[:3, 1] *= -1
            T_inv_transform[:3, 2] *= -1

            rot = R.from_matrix(T_inv_transform[:3, :3])
            qx, qy, qz, qw = rot.as_quat()
            tx, ty, tz = T_inv_transform[:3, 3]

            f.write(f"{int(t)} {tx:.9f} {ty:.9f} {tz:.9f} "
                    f"{qx:.9f} {qy:.9f} {qz:.9f} {qw:.9f}\n")

if __name__ == "__main__":
    # 讀取兩組軌跡
    poses1, ts1 = load_poses_txt("data/ORB2/4210W/4210W3/groundtruth.txt")
    poses2, ts2 = load_poses_txt("data/ORB2/4210N/4210N3/groundtruth.txt")
    poses3, ts3 = load_poses_txt("data/ORB2/4210E/4210E3/groundtruth.txt")
    poses4, ts4 = load_poses_txt("data/ORB2/4210S/4210S1/groundtruth.txt")

    # 讀取兩個 mesh
    mesh1 = o3d.io.read_triangle_mesh("output/ORB2/4210W/4210W3/demo1/mesh_track133.ply")
    mesh2 = o3d.io.read_triangle_mesh("output/ORB2/4210N/4210N3/demo1/mesh_track51.ply")
    mesh3 = o3d.io.read_triangle_mesh("output/ORB2/4210E/4210E3/demo1/mesh_track113.ply")
    mesh4 = o3d.io.read_triangle_mesh("output/ORB2/4210S/4210S1/demo1/mesh_track85.ply")

    #### 調整 mesh 1 ####
    Rx1 = np.eye(4)
    Rx1[:3, :3] = R.from_euler('x', -10, degrees=True).as_matrix()

    mesh1.transform(Rx1)
    poses1 = transform_poses(poses1, Rx1)

    #### 調整 mesh 2 ####
    Rz2 = np.eye(4)
    Rz2[:3, :3] = R.from_euler('z', -90, degrees=True).as_matrix()
    Rx2 = np.eye(4)
    Rx2[:3, :3] = R.from_euler('x', -3, degrees=True).as_matrix()


    mesh2.transform(Rz2)
    mesh2.transform(Rx2)
    poses2 = transform_poses(poses2, Rz2)
    poses2 = transform_poses(poses2, Rx2)

    #### 調整 mesh 3 ####
    Rz3 = np.eye(4)
    Rz3[:3, :3] = R.from_euler('z', 180, degrees=True).as_matrix()

    mesh3.transform(Rz3)
    poses3 = transform_poses(poses3, Rz3)

    #### 調整 mesh 4 ####
    Rz4 = np.eye(4)
    Rz4[:3, :3] = R.from_euler('z', 170, degrees=True).as_matrix()
    Rx4 = np.eye(4)
    Rx4[:3, :3] = R.from_euler('x', 0, degrees=True).as_matrix()

    mesh4.transform(Rz4)
    mesh4.transform(Rx4)
    poses4 = transform_poses(poses4, Rz4)
    poses4 = transform_poses(poses4, Rx4)



    # mesh 1 2 做合併
    translation = poses1[-1][:3, 3] - poses2[0][:3, 3]
    T_translation = np.eye(4)
    T_translation[:3, 3] = translation

    mesh2.transform(T_translation)
    poses2_transformed = transform_poses(poses2, T_translation)
    mesh1 += mesh2

    # mesh 1 3 做合併
    translation = poses2_transformed[-1][:3, 3] - poses3[0][:3, 3]
    T_translation = np.eye(4)
    T_translation[:3, 3] = translation

    mesh3.transform(T_translation)
    poses3_transformed = transform_poses(poses3, T_translation)
    mesh1 += mesh3

    # mesh 1 4 做合併
    translation = poses3_transformed[-1][:3, 3] - poses4[0][:3, 3]
    translation[2] -= 0.5
    T_translation = np.eye(4)
    T_translation[:3, 3] = translation

    mesh4.transform(T_translation)
    poses4_transformed = transform_poses(poses4, T_translation)
    mesh1 += mesh4

    # 產生軌跡線
    traj1 = create_trajectory_lines(poses1)
    traj2 = create_trajectory_lines(poses2_transformed)
    traj3 = create_trajectory_lines(poses3_transformed)
    traj4 = create_trajectory_lines(poses4_transformed)

    # 最後合併全部
    all_poses = np.vstack([poses1, poses2_transformed, poses3_transformed, poses4_transformed])
    all_timestamps = np.hstack([ts1, ts2, ts3, ts4])

    save_poses_txt("merged_groundtruth.txt", all_poses, all_timestamps)

    # 建一個座標軸
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
        size=0.5,  # 座標軸長度
        origin=[0, 0, 0]  # 原點位置
    )

    # 顯示 mesh + 座標軸
    o3d.visualization.draw_geometries([mesh1, coord_frame])
