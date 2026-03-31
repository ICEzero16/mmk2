import numpy as np
from pathlib import Path


def load_camera_params():
    camera_intrinsic = None
    camera_dist_coeffs = None
    file_path = Path(__file__).resolve().parent / "camera_params.txt"

    with open(file_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            if "[Intrinsic Matrix]" in line:
                f.readline()
                matrix = []
                for _ in range(3):
                    row = f.readline().strip().split()
                    matrix.append([float(x) for x in row])
                camera_intrinsic = np.array(matrix)

            elif "[Distortion Coefficients]" in line:
                f.readline()
                dist_coeffs = []
                for _ in range(5):
                    coeff = float(f.readline().strip())
                    dist_coeffs.append(coeff)
                camera_dist_coeffs = np.array(dist_coeffs)

    return camera_intrinsic, camera_dist_coeffs
