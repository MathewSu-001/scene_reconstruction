import open3d as o3d
import numpy as np
from scipy.spatial.transform import Rotation as R
import argparse
import os

# -------------------
# 載入 poses txt
# -------------------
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

# -------------------
# 畫相機模型
# -------------------
def create_camera_mesh(scale=0.05, color=[1, 0, 0]):
    points = [
        [0, 0, 0],
        [scale, scale * 0.75, scale * 1.5],
        [-scale, scale * 0.75, scale * 1.5],
        [-scale, -scale * 0.75, scale * 1.5],
        [scale, -scale * 0.75, scale * 1.5]
    ]
    lines = [
        [0, 1], [0, 2], [0, 3], [0, 4],
        [1, 2], [2, 3], [3, 4], [4, 1]
    ]
    camera = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(points),
        lines=o3d.utility.Vector2iVector(lines)
    )
    camera.paint_uniform_color(color)

    flip_z = np.eye(4)
    flip_z[:3, :3] = R.from_euler('y', 180, degrees=True).as_matrix()
    camera.transform(flip_z)
    return camera

# -------------------
# 主程式
# -------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize mesh and camera poses")
    parser.add_argument("-mesh", required=True, help="Path to mesh file (.ply)")
    parser.add_argument("-pose", required=True, help="Path to pose file (.txt)")
    parser.add_argument("--ipad", action="store_true", help="Use iPad pose format")
    args = parser.parse_args()

    if not os.path.exists(args.mesh):
        raise FileNotFoundError(f"Mesh file not found: {args.mesh}")
    if not os.path.exists(args.pose):
        raise FileNotFoundError(f"Pose file not found: {args.pose}")

    # 1. 載入場景點雲
    mesh_gt = o3d.io.read_triangle_mesh(args.mesh)

    # 2. 載入位姿
    if args.ipad:
        poses = load_ipad_poses(args.pose)
    else:
        poses = load_tum_poses(args.pose)

    # 3. 軌跡線
    trajectory_points = [pose[:3, 3] for pose in poses]
    trajectory_lines = [[i, i+1] for i in range(len(trajectory_points) - 1)]
    trajectory = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(trajectory_points),
        lines=o3d.utility.Vector2iVector(trajectory_lines)
    )
    trajectory.paint_uniform_color([0, 1, 0])

    # 4. 建立相機模型
    camera_models = []
    for pose in poses[::10]:  # 每隔10幀畫一個相機
        cam = create_camera_mesh(scale=0.1, color=[1, 0, 0])
        cam.transform(pose)
        camera_models.append(cam)

    # 5. 座標軸
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
        size=0.5,
        origin=[0, 0, 0]
    )

    # 6. 顯示
    o3d.visualization.draw_geometries([mesh_gt, coord_frame, trajectory] + camera_models)
