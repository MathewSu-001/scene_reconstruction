import open3d as o3d
import numpy as np
def load_fountain_dataset():
    rgbd_images = []
    fountain_rgbd_dataset = o3d.data.SampleFountainRGBDImages()
    for i in range(len(fountain_rgbd_dataset.depth_paths)):
        depth = o3d.io.read_image(fountain_rgbd_dataset.depth_paths[i])
        color = o3d.io.read_image(fountain_rgbd_dataset.color_paths[i])
        rgbd_image = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color, depth, convert_rgb_to_intensity=False)
        rgbd_images.append(rgbd_image)

    camera_trajectory = o3d.io.read_pinhole_camera_trajectory(
        fountain_rgbd_dataset.keyframe_poses_log_path)
    mesh = o3d.io.read_triangle_mesh(
        fountain_rgbd_dataset.reconstruction_path)

    return mesh, rgbd_images, camera_trajectory

# Load dataset
mesh, rgbd_images, camera_trajectory = load_fountain_dataset()

# Optimize texture and save the mesh as texture_mapped.ply
# This is implementation of following paper
# Q.-Y. Zhou and V. Koltun,
# Color Map Optimization for 3D Reconstruction with Consumer Depth Cameras,
# SIGGRAPH 2014

# Run rigid optimization.
maximum_iteration = 300
with o3d.utility.VerbosityContextManager(
        o3d.utility.VerbosityLevel.Debug) as cm:
    mesh, camera_trajectory = o3d.pipelines.color_map.run_rigid_optimizer(
        mesh, rgbd_images, camera_trajectory,
        o3d.pipelines.color_map.RigidOptimizerOption(
            maximum_iteration=maximum_iteration))

# 加上座標軸（預設大小為 1，可調整）
axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0, origin=[0, 0, 0])

# 顯示 mesh 和 座標軸
o3d.visualization.draw_geometries([mesh, axis])

# 查看是否有對齊
for i, (rgbd, cam_param) in enumerate(zip(rgbd_images, camera_trajectory.parameters)):
    intrinsic = cam_param.intrinsic
    extrinsic = cam_param.extrinsic  # world-to-camera

    pcd = o3d.geometry.PointCloud.create_from_rgbd_image(
        rgbd, intrinsic,
        extrinsic=np.linalg.inv(extrinsic)
    )

    pcd = pcd.voxel_down_sample(voxel_size=0.01)

    axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0, origin=[0, 0, 0])

    print(f"Showing keyframe {i}")
    o3d.visualization.draw_geometries([pcd, axis])
