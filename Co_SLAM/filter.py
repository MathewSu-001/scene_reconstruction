import open3d as o3d
import numpy as np
from tools.vis_cameras import visualize, draw_cuboid

# 讀入 mesh
mesh = o3d.io.read_triangle_mesh("output/ORB2/2f_outside/2fout_ipad/demo/mesh_track98.ply")

# Step 1: 先清理 mesh（可選但建議）
# mesh.remove_degenerate_triangles()
# mesh.remove_duplicated_triangles()
# mesh.remove_duplicated_vertices()
# mesh.remove_non_manifold_edges()
# mesh.remove_unreferenced_vertices()

# Step 2: 定義立方體區域
min_bound = np.array([-1.0, -3.5, -1.3])
max_bound = np.array([3.0, 2.5, 1.5])

# Step 3: 找出每個 triangle 是否要被移除
vertices = np.asarray(mesh.vertices)
triangles = np.asarray(mesh.triangles)

# 找出哪些 triangle 的所有頂點都落在該範圍內
triangle_mask = np.all(
    np.logical_and(
        vertices[triangles] >= min_bound,
        vertices[triangles] <= max_bound
    ),
    axis=(1, 2)
)

# Step 4: 刪除這些 triangle
mesh.remove_triangles_by_mask(triangle_mask)
mesh.remove_unreferenced_vertices()

# Step 5: 顯示結果
o3d.visualization.draw_geometries([mesh])

# Step 6: 儲存結果
o3d.io.write_triangle_mesh("output/ORB2/2f_outside/2fout_ipad/demo/mesh_track98_filter.ply", mesh)
# 將 mesh 轉為點雲（使用頂點）
# pcd = o3d.geometry.PointCloud()
# pcd.points = mesh.vertices
# pcd.colors = mesh.vertex_colors  # 若有顏色也可一起轉換

# # # 可視化點雲而非 mesh
# visualize(extrinsics=None, things_to_draw=[pcd])
