import os
import torch
import numpy as np
import trimesh
import marching_cubes as mcubes
import cumcubes
from matplotlib import pyplot as plt

import open3d as o3d
import time

#### GO-Surf ####
def coordinates(voxel_dim, device: torch.device, flatten=True):
    if type(voxel_dim) is int:
        nx = ny = nz = voxel_dim
    else:
        nx, ny, nz = voxel_dim[0], voxel_dim[1], voxel_dim[2]
    x = torch.arange(0, nx, dtype=torch.long, device=device)
    y = torch.arange(0, ny, dtype=torch.long, device=device)
    z = torch.arange(0, nz, dtype=torch.long, device=device)
    x, y, z = torch.meshgrid(x, y, z, indexing="ij")

    if not flatten:
        return torch.stack([x, y, z], dim=-1)

    return torch.stack((x.flatten(), y.flatten(), z.flatten()))
#### ####

def getVoxels(x_max, x_min, y_max, y_min, z_max, z_min, voxel_size=None, resolution=None):

    if not isinstance(x_max, float):
        x_max = float(x_max)
        x_min = float(x_min)
        y_max = float(y_max)
        y_min = float(y_min)
        z_max = float(z_max)
        z_min = float(z_min)
    
    if voxel_size is not None:
        Nx = round((x_max - x_min) / voxel_size + 0.0005)
        Ny = round((y_max - y_min) / voxel_size + 0.0005)
        Nz = round((z_max - z_min) / voxel_size + 0.0005)

        tx = torch.linspace(x_min, x_max, Nx + 1)
        ty = torch.linspace(y_min, y_max, Ny + 1)
        tz = torch.linspace(z_min, z_max, Nz + 1)
    else:
        tx = torch.linspace(x_min, x_max, resolution)
        ty = torch.linspace(y_min, y_max,resolution)
        tz = torch.linspace(z_min, z_max, resolution)


    return tx, ty, tz

def get_batch_query_fn(query_fn, num_args=1, device=None):

    if num_args == 1:
        fn = lambda f, i0, i1: query_fn(f[i0:i1, None, :].to(device))
    else:
        fn = lambda f, f1, i0, i1: query_fn(f[i0:i1, None, :].to(device), f1[i0:i1, :].to(device))


    return fn

#### NeuralRGBD ####
@torch.no_grad()
def extract_mesh(query_fn, config, bounding_box, index,  marching_cube_bound=None, color_func = None, voxel_size=None, resolution=None, isolevel=0.0, scene_name='', mesh_savepath='', final = False):
    '''
    Extracts mesh from the scene model using marching cubes (Adapted from NeuralRGBD)
    '''
    # Query network on dense 3d grid of points
    if marching_cube_bound is None:
        marching_cube_bound = bounding_box

    x_min, y_min, z_min = marching_cube_bound[:, 0]
    x_max, y_max, z_max = marching_cube_bound[:, 1]

    tx, ty, tz = getVoxels(x_max, x_min, y_max, y_min, z_max, z_min, voxel_size, resolution)
    # query_pts = torch.stack(torch.meshgrid(tx, ty, tz, indexing='ij'), -1).to(torch.float32).to(bounding_box.device)

    
    # sh = query_pts.shape
    # flat = query_pts.reshape([-1, 3])

    # if config['grid']['tcnn_encoding']:
    #     flat = (flat - bounding_box[:, 0]) / (bounding_box[:, 1] - bounding_box[:, 0])
    #     # flat = (flat - bounding_box_cpu[:, 0]) / (bounding_box_cpu[:, 1] - bounding_box_cpu[:, 0])

    # fn = get_batch_query_fn(query_fn, device=bounding_box.device)

    # chunk = 1024 * 64
    # if final:
    #     raw = [fn(flat, i, i + chunk).cpu().data.numpy() for i in range(0, flat.shape[0], chunk)]

    #     raw = np.concatenate(raw, 0).astype(np.float32)
    #     raw = np.reshape(raw, list(sh[:-1]) + [-1]).squeeze()
    # else:
    #     with torch.no_grad():
    #         raw_list = [fn(flat, i, i + chunk) for i in range(0, flat.shape[0], chunk)]
    #         # raw = torch.cat(raw_list, dim=0).reshape(list(sh[:-1]) + [-1]).cpu().numpy() #for mcubes
    #         raw = torch.cat(raw_list, dim=0).reshape(list(sh[:-1]) + [-1]).squeeze().to(bounding_box.device) #for cumcubes 

    result_chunks = []

    chunk = 1024 * 64  # 每次送進網路的最大筆數
    device = bounding_box.device

    with torch.no_grad():
        for i in range(len(tz)):
            # 生成 (len(tx), len(ty), 1, 3) 的子 grid
            tz_slice = tz[i:i+1]
            query_pts_slice = torch.stack(
                torch.meshgrid(tx, ty, tz_slice, indexing='ij'), -1
            ).to(torch.float32).to(device)  # shape: (X, Y, 1, 3)
            
            flat = query_pts_slice.reshape(-1, 3)

            if config['grid']['tcnn_encoding']:
                flat = (flat - bounding_box[:, 0]) / (bounding_box[:, 1] - bounding_box[:, 0])

            fn = get_batch_query_fn(query_fn, device=device)

            raw_list = [fn(flat, j, j + chunk) for j in range(0, flat.shape[0], chunk)]
            raw = torch.cat(raw_list, dim=0)

            raw = raw.reshape(len(tx), len(ty), -1)  # 注意此處維度依你的 model output 而定
            result_chunks.append(raw)  # 繼續用在 GPU 中其他流程

        raw = torch.cat(result_chunks, dim=2).squeeze().to(device)


    print('Running Marching Cubes')
    start_time = time.time()
#   vertices, triangles = mcubes.marching_cubes(raw, isolevel, truncation=3.0) #Marching Cubes took 24.117046 seconds done (4071712, 3) (7874108, 3)
    vertices, triangles = cumcubes.marching_cubes(raw, 0.0, verbose=False) # Marching Cubes took 0.114972 seconds done torch.Size([9042275, 3]) torch.Size([18040612, 3])
    end_time = time.time()
    print('done', vertices.shape, triangles.shape)
    print(f"Marching Cubes took {end_time - start_time:.6f} seconds")

    # -------- Normalize & Transform (通用寫法：先用 tensor 處理) --------
    device = "cuda:0" 
    vertices = vertices[:, :3] # vertice:  <class 'torch.Tensor'>
    triangles = triangles[:, :3] # triangle: <class 'torch.Tensor'>

    dims = torch.tensor([tx.shape[0] - 1, ty.shape[0] - 1, tz.shape[0] - 1], dtype=torch.float32, device=device)
    scale = torch.tensor([tx[-1] - tx[0], ty[-1] - ty[0], tz[-1] - tz[0]], dtype=torch.float32, device=device)
    offset = torch.tensor([tx[0], ty[0], tz[0]], dtype=torch.float32, device=device)
    sc_factor = torch.tensor(config['data']['sc_factor'], dtype=torch.float32, device=device)
    translation = torch.tensor(config['data']['translation'], dtype=torch.float32, device=device)

    # normalize & rescale
    vertices = vertices / dims.unsqueeze(0)
    vertices = vertices * scale.unsqueeze(0) + offset.unsqueeze(0)
    vertices = vertices / sc_factor.unsqueeze(0) - translation.unsqueeze(0)

    # -------- 根據 final 建立 Open3D Mesh --------
    # Tensor version (supports CUDA/CPU)
    vertices_np = vertices.detach().cpu().numpy()
    triangles_np = triangles.detach().cpu().numpy()

    mesh = o3d.t.geometry.TriangleMesh(o3d.core.Device("CUDA:0")) 
    mesh.vertex.positions = o3d.core.Tensor(vertices_np, dtype=o3d.core.float32, device=mesh.device)
    mesh.triangle.indices = o3d.core.Tensor(triangles_np, dtype=o3d.core.int32, device=mesh.device)
   
    if color_func is not None and not config['mesh']['render_color']:#run this 
        if config['grid']['tcnn_encoding']:
            vert_flat = (vertices.to(bounding_box) - bounding_box[:, 0]) / (bounding_box[:, 1] - bounding_box[:, 0])


        fn_color = get_batch_query_fn(color_func, 1, device=bounding_box.device)

        chunk = 1024 * 64

        with torch.no_grad():
            raw_list = [fn_color(vert_flat,  i, i + chunk) for i in range(0, vert_flat.shape[0], chunk)]
            raw = torch.cat(raw_list, dim=0).reshape(list(vert_flat.shape[:-1]) + [-1]).cpu().numpy()
            color = raw.astype(np.float32)

        # mesh = trimesh.Trimesh(vertices, triangles, process=False, vertex_colors=color)
        
        # start_time = time.time()
        # mesh.vertex_colors = o3d.utility.Vector3dVector(color)
        # mesh.compute_vertex_normals()
        # end_time = time.time()


        ### tensor version ### 
        dtype_f = o3d.core.float32
        mesh.vertex.normals = o3d.core.Tensor(vertices_np, dtype_f)
        mesh.vertex.colors = o3d.core.Tensor(color, dtype_f)
    
    elif color_func is not None and config['mesh']['render_color']:
        print('rendering surface color')
        mesh = trimesh.Trimesh(vertices, triangles, process=False)
        vertex_normals = torch.from_numpy(mesh.vertex_normals)
        fn_color = get_batch_query_fn(color_func, 2, device=bounding_box.device)
        raw = [fn_color(torch.from_numpy(vertices), vertex_normals,  i, i + chunk).cpu().data.numpy() for i in range(0, vertices.shape[0], chunk)]

        sh = vertex_normals.shape
        
        raw = np.concatenate(raw, 0).astype(np.float32)
        color = np.reshape(raw, list(sh[:-1]) + [-1])
        mesh = trimesh.Trimesh(vertices, triangles, process=False, vertex_colors=color)

    else:
        # Create mesh
        mesh = trimesh.Trimesh(vertices, triangles, process=False)

    # 判斷是否需要轉 legacy
    if isinstance(mesh, o3d.t.geometry.TriangleMesh):
        mesh = mesh.to_legacy()

    if final or index % 50 == 0: #every 500 frames vis
        os.makedirs(os.path.split(mesh_savepath)[0], exist_ok=True)
        o3d.io.write_triangle_mesh(mesh_savepath, mesh)
        print('Mesh saved')   
    # print('hoho',mesh_savepath) -> hoho output/TUM/fr_office/demo/mesh_track0.ply
    # mesh.export(mesh_savepath)
    # mesh.show()
    return mesh
#### #### 

#### SimpleRecon ####
def colormap_image(
        image_1hw,
        mask_1hw=None,
        invalid_color=(0.0, 0, 0.0),
        flip=True,
        vmin=0.0,
        vmax=5.0,
        return_vminvmax=False,
        colormap="turbo",
):
    """
    Colormaps a one channel tensor using a matplotlib colormap.
    Args:
        image_1hw: the tensor to colomap.
        mask_1hw: an optional float mask where 1.0 donates valid pixels.
        colormap: the colormap to use. Default is turbo.
        invalid_color: the color to use for invalid pixels.
        flip: should we flip the colormap? True by default.
        vmin: if provided uses this as the minimum when normalizing the tensor.
        vmax: if provided uses this as the maximum when normalizing the tensor.
            When either of vmin or vmax are None, they are computed from the
            tensor.
        return_vminvmax: when true, returns vmin and vmax.
    Returns:
        image_cm_3hw: image of the colormapped tensor.
        vmin, vmax: returned when return_vminvmax is true.
    """
    valid_vals = image_1hw if mask_1hw is None else image_1hw[mask_1hw.bool()]
    if vmin is None:
        vmin = valid_vals.min()
    if vmax is None:
        vmax = valid_vals.max()

    cmap = torch.Tensor(
        plt.cm.get_cmap(colormap)(
            torch.linspace(0, 1, 256)
        )[:, :3]
    ).to(image_1hw.device)
    if flip:
        cmap = torch.flip(cmap, (0,))

    h, w = image_1hw.shape[1:]

    image_norm_1hw = (image_1hw - vmin) / (vmax - vmin)
    image_int_1hw = (torch.clamp(image_norm_1hw * 255, 0, 255)).byte().long()

    image_cm_3hw = cmap[image_int_1hw.flatten(start_dim=1)
    ].permute([0, 2, 1]).view([-1, h, w])

    if mask_1hw is not None:
        invalid_color = torch.Tensor(invalid_color).view(3, 1, 1).to(image_1hw.device)
        image_cm_3hw = image_cm_3hw * mask_1hw + invalid_color * (1 - mask_1hw)

    if return_vminvmax:
        return image_cm_3hw, vmin, vmax
    else:
        return image_cm_3hw





