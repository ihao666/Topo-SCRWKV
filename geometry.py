"""Binary target geometry used only for correction-head training."""
import numpy as np


def binary_skeleton(mask):
    """Zhang-Suen thinning using NumPy; no new skimage/scipy dependency."""
    image = np.pad((np.asarray(mask) > 0).astype(np.uint8), 1)
    for _ in range(sum(image.shape)):
        changed = False
        for phase in (0, 1):
            center = image[1:-1, 1:-1]
            ring = [image[:-2, 1:-1], image[:-2, 2:], image[1:-1, 2:], image[2:, 2:],
                    image[2:, 1:-1], image[2:, :-2], image[1:-1, :-2], image[:-2, :-2]]
            count = sum(ring)
            transitions = sum(((ring[k] == 0) & (ring[(k + 1) % 8] == 1)).astype(np.uint8)
                              for k in range(8))
            if phase == 0:
                preserve = (ring[0] * ring[2] * ring[4] == 0) & (ring[2] * ring[4] * ring[6] == 0)
            else:
                preserve = (ring[0] * ring[2] * ring[6] == 0) & (ring[0] * ring[4] * ring[6] == 0)
            remove = (center == 1) & (count >= 2) & (count <= 6) & (transitions == 1) & preserve
            if remove.any():
                center[remove] = 0
                changed = True
        if not changed:
            return image[1:-1, 1:-1].copy()
    raise RuntimeError('Skeleton thinning did not converge')
