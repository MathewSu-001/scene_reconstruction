import os
def load_file(filepath):
    with open(filepath, 'r') as f:
        lines = f.readlines()
    entries = []
    for line in lines:
        if line.startswith("#") or line.strip() == "":
            continue
        parts = line.strip().split()
        if len(parts) >= 2:
            timestamp = float(parts[0])
            filename = parts[1]
            entries.append((timestamp, filename))
    return entries

def associate(rgb_list, depth_list, max_diff=0.02):
    depth_index = 0
    matches = []
    used_depths = set()

    for rgb_time, rgb_file in rgb_list:
        best_match = None
        best_diff = max_diff + 1

        for i in range(depth_index, len(depth_list)):
            depth_time, depth_file = depth_list[i]
            if i in used_depths:
                continue
            diff = abs(rgb_time - depth_time)
            if diff < best_diff:
                best_diff = diff
                best_match = (depth_time, depth_file, i)
            elif depth_time > rgb_time + max_diff:
                break

        if best_match and best_diff <= max_diff:
            depth_time, depth_file, matched_idx = best_match
            matches.append((rgb_time, rgb_file, depth_time, depth_file))
            used_depths.add(matched_idx)

    return matches

def main():
    base_data_directory = 'datasets/tum/rgbd_dataset_freiburg1_desk'
    rgb_file = os.path.join(base_data_directory, 'rgb.txt')
    depth_file = os.path.join(base_data_directory, 'depth.txt')
    ass_file = os.path.join(base_data_directory, 'association.txt')


    rgb_entries = load_file(rgb_file)
    depth_entries = load_file(depth_file)

    matches = associate(rgb_entries, depth_entries, max_diff=0.02)

    with open(ass_file, "w") as f:
        for rgb_time, rgb_file, depth_time, depth_file in matches:
            f.write(f"{rgb_time:.6f} {rgb_file} {depth_time:.6f} {depth_file}\n")

if __name__ == "__main__":
    main()
