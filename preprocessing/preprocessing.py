
import cv2
import numpy as np


# 1. Validate Input Image
def validate_image(image):
    if image is None:
        raise ValueError("Image is empty")

    if not isinstance(image, np.ndarray):
        raise TypeError("Image must be a NumPy array")

    if image.dtype != np.uint8:
        raise ValueError("Image must have uint8 data type")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must be an RGB color image")

    if image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError("Image dimensions cannot be zero")

    return True


# 2. Gaussian Blur
def apply_gaussian_blur(image, kernel_size=5):
    validate_image(image)

    if kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError("Kernel size must be a positive odd number")

    return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)


# 3. Sobel Edge-Based Approach
def apply_sobel(image):
    validate_image(image)

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)

    edges = cv2.magnitude(sobel_x, sobel_y)
    return cv2.convertScaleAbs(edges)


# 4. Region-Based Approach (Region Growing)
def apply_region_growing(image, seed_point, threshold=15):
    validate_image(image)

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape

    if seed_point is None or len(seed_point) != 2:
        raise ValueError("A valid seed point (x, y) is required")

    x, y = seed_point

    if not (0 <= x < w and 0 <= y < h):
        raise ValueError("Seed point is outside the image")

    if threshold < 0:
        raise ValueError("Threshold cannot be negative")

    region_mask = np.zeros((h + 2, w + 2), np.uint8)

    cv2.floodFill(
        gray.copy(),
        region_mask,
        (int(x), int(y)),
        255,
        loDiff=threshold,
        upDiff=threshold,
        flags=(
            4
            | (255 << 8)
            | cv2.FLOODFILL_MASK_ONLY
            | cv2.FLOODFILL_FIXED_RANGE
        )
    )

    return region_mask[1:-1, 1:-1]
