from pathlib import Path
import numpy as np


def load_xyz(path):
    """Load XYZ from NPY or LAS/LAZ; center before casting to float32."""
    path = Path(path)
    if path.suffix.lower() == ".npy":
        xyz = np.load(path)[:, :3].astype(np.float64)
    else:
        import laspy
        las = laspy.read(path)
        xyz = np.column_stack((las.x, las.y, las.z))
    return (xyz - xyz.mean(axis=0)).astype(np.float32)
