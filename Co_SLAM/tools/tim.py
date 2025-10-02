import os
import json
import numpy as np
from scipy.spatial.transform import Rotation

def create_rgb_txt(data_folder):
    """
    Creates rgb.txt listing image files in the rgb folder.

    Args:
        data_folder: The path to the main data folder (e.g., "./data/TUM/2f3").
    """

    rgb_folder = os.path.join(data_folder, "rgb")
    rgb_txt_path = os.path.join(data_folder, "rgb.txt")

    with open(rgb_txt_path, "w") as f:
        for image_path in sorted(os.listdir(rgb_folder), key=lambda x: int(os.path.splitext(x)[0])):
            f.write(f"{os.path.splitext(image_path)[0]} {'rgb'}/{image_path}\n")

    print(f"rgb.txt created successfully at {rgb_txt_path}")


def create_depth_txt(data_folder):
    """
    Creates depth.txt listing depth image files in the depth folder.

    Args:
        data_folder: The path to the main data folder (e.g., "./data/TUM/2f3").
    """

    depth_folder = os.path.join(data_folder, "depth")
    depth_txt_path = os.path.join(data_folder, "depth.txt")

    with open(depth_txt_path, "w") as f:
        for image_path in sorted(os.listdir(depth_folder), key=lambda x: int(os.path.splitext(x)[0])):
            f.write(f"{os.path.splitext(image_path)[0]} {'depth'}/{image_path}\n")

    print(f"depth.txt created successfully at {depth_txt_path}")


def create_groundtruth_txt(data_folder):
    """
    Creates groundtruth.txt from transforms.json, converting matrices to index tx ty tz qx qy qz qw format.

    Args:
        data_folder: The path to the main data folder (e.g., "./data/TUM/2f3").
    """

    transforms_json_path = os.path.join(data_folder, "transforms.json")
    groundtruth_txt_path = os.path.join(data_folder, "groundtruth.txt")

    if not os.path.exists(transforms_json_path):
        print(f"Error: transforms.json not found at {transforms_json_path}")
        return

    with open(transforms_json_path, "r") as f:
        transforms_data = json.load(f)
        
    with open(groundtruth_txt_path, "w") as f:
        for i, frame_data in enumerate(transforms_data["frames"]):
            # Extract the transform matrix
            transform_matrix = np.array(frame_data["transform_matrix"])

            # Extract translation
            tx, ty, tz = transform_matrix[:3, 3]

            # Extract rotation (convert to quaternion)
            rotation_matrix = transform_matrix[:3, :3]
            rotation = Rotation.from_matrix(rotation_matrix)
            qx, qy, qz, qw = rotation.as_quat()

            # Write to groundtruth.txt
            f.write(f"{i} {tx:.6f} {ty:.6f} {tz:.6f} {qx:.6f} {qy:.6f} {qz:.6f} {qw:.6f}\n")

    print(f"groundtruth.txt created successfully at {groundtruth_txt_path}")


# Example usage:
data_folder = "data/ORB2/4210E/4210E_ipad"
create_rgb_txt(data_folder)
create_depth_txt(data_folder)
create_groundtruth_txt(data_folder)