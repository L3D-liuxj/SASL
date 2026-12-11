

import numpy as np


def center_point_cloud(coord):
    """Center point cloud by subtracting the XYZ centroid."""
    mean_x = np.mean(coord[:, 0])
    mean_y = np.mean(coord[:, 1])
    mean_z = np.mean(coord[:, 2])
    coord = coord - [mean_x, mean_y, mean_z]
    return coord

def normalize_to_unit_sphere(x):
    """Center point cloud at the origin and scale it to unit sphere."""
    if len(x) == 0:
        return x
    centroid = np.mean(x, axis=0)
    x = x - centroid
    furthest_distance = np.max(np.linalg.norm(x, axis=1))
    if furthest_distance > 0:
        x = x / furthest_distance
    return x.astype(np.float32)