import numpy as np


def jitter_pointcloud(pointcloud, sigma=0.01, clip=0.02):
    """
    Input:
        pointcloud: pointcloud data, [B, C, N]
        sigma:
        clip:
    Return:
        A jittered shape
    """
    N, C = pointcloud.shape
    pointcloud += np.clip(sigma * np.random.randn(N, C), -1*clip, clip)
    return pointcloud.astype('float32')


def rotate_shape(x, axis, angle):
    """
    Input:
        x: pointcloud data, [B, C, N]
        axis: axis to do rotation about
        angle: rotation angle
    Return:
        A rotated shape
    """
    R_x = np.asarray([[1, 0, 0], [0, np.cos(angle), -np.sin(angle)], [0, np.sin(angle), np.cos(angle)]])
    R_y = np.asarray([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])
    R_z = np.asarray([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])

    if axis == "x":
        return x.dot(R_x).astype('float32')
    elif axis == "y":
        return x.dot(R_y).astype('float32')
    else:
        return x.dot(R_z).astype('float32')

def random_scale_point_cloud(coord, scale=(0.95, 1.05), anisotropic=False):
    """Randomly scale point cloud coordinates."""
    scale = np.asarray(scale, dtype=np.float32)
    if scale.size != 2 or scale[0] > scale[1]:
        raise ValueError(f"Invalid scale range: {scale}")
    factors = (np.random.uniform(
        scale[0], scale[1], 3 if anisotropic else 1 )
               .astype(np.float32))
    return (coord * factors).astype(np.float32)

def augment_forest_pointcloud(
    coord,
    use_slope_rotation=True,
    use_z_rotation=True,
    use_jitter=True,
    use_random_scale=False,
    max_slope_deg=10.0,
    scale=(0.95, 1.05),
    anisotropic=False,
):
    """Apply forest point-cloud augmentation."""
    if use_slope_rotation:
        max_slope_rad = np.radians(max_slope_deg)
        angle_x = np.random.uniform(-max_slope_rad, max_slope_rad)
        angle_y = np.random.uniform(-max_slope_rad, max_slope_rad)
        coord = rotate_shape(coord, axis="x", angle=angle_x)
        coord = rotate_shape(coord, axis="y", angle=angle_y)

    if use_z_rotation:
        angle_z = np.random.uniform(0, 2 * np.pi)
        coord = rotate_shape(coord, axis="z", angle=angle_z)

    if use_jitter:
        coord = jitter_pointcloud(coord)

    if use_random_scale:
        coord = random_scale_point_cloud(coord, scale, anisotropic)

    return coord.astype(np.float32)


