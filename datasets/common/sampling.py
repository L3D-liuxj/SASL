import numpy as np


def random_sample_indices(num_points, target_num, seed=None):
    """Randomly sample point indices."""
    if num_points < target_num:
        raise ValueError(f"Plot has {num_points} points; at least {target_num} are required.")
    if num_points == target_num:
        indices = np.arange(num_points)
    elif seed is None:
        indices = np.random.choice(num_points, target_num, replace=False)
    else:
        rng = np.random.default_rng(seed)
        indices = rng.choice(num_points, target_num, replace=False)


    return indices


def sample_point_attributes(target_num, seed=None, **arrays):
    """Sample all point-wise arrays using the same indices."""
    if not arrays:
        raise ValueError("At least one point-wise array is required.")

    first = next(iter(arrays.values()))
    num_points = first.shape[0]
    indices = random_sample_indices(num_points, target_num, seed)

    sampled = {
        name: array[indices].astype(np.float32)
        for name, array in arrays.items()
    }
    return sampled, indices

