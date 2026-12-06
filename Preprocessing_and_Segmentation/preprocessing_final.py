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
    if not isinstance(kernel_size, int) or kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError("Kernel size must be a positive odd integer")
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)


# 3. Sobel Edge-Based Approach
def apply_sobel(image):
    validate_image(image)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    edges = cv2.magnitude(sobel_x, sobel_y)
    return cv2.convertScaleAbs(edges)


# 4. Region-Based Approach (Manual Seed - kept for comparison)
def apply_region_growing(image, seed_point, threshold=15):
    validate_image(image)
    if seed_point is None or len(seed_point) != 2:
        raise ValueError("A valid seed point (x, y) is required")

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    x, y = seed_point

    if not (0 <= x < w and 0 <= y < h):
        raise ValueError("Seed point is outside the image")
    if threshold < 0:
        raise ValueError("Threshold cannot be negative")

    region_mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(
        gray.copy(), region_mask, (int(x), int(y)), 255,
        loDiff=threshold, upDiff=threshold,
        flags=4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE
    )
    return region_mask[1:-1, 1:-1]


# 5. Automatic Region Growing using the Leaf Mask
def apply_region_growing_auto(image, leaf_mask, threshold=25):
    validate_image(image)

    if leaf_mask is None or not isinstance(leaf_mask, np.ndarray):
        raise ValueError("Leaf mask is missing or invalid")
    if leaf_mask.ndim != 2:
        raise ValueError("Leaf mask must be a grayscale image")
    if leaf_mask.shape != image.shape[:2]:
        raise ValueError("Image and leaf mask dimensions must match")
    if threshold < 0:
        raise ValueError("Threshold cannot be negative")

    binary_mask = np.where(leaf_mask > 0, 255, 0).astype(np.uint8)
    if not np.any(binary_mask):
        raise ValueError("Leaf mask is empty")

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    # Select the point furthest from the leaf-mask boundary
    distance = cv2.distanceTransform(binary_mask, cv2.DIST_L2, 5)
    y, x = np.unravel_index(np.argmax(distance), distance.shape)
    seed_point = (int(x), int(y))

    # Prevent region growing outside the leaf mask
    h, w = gray.shape
    flood_mask = np.zeros((h + 2, w + 2), np.uint8)
    flood_mask[1:-1, 1:-1] = np.where(binary_mask == 0, 1, 0).astype(np.uint8)

    # Floating-range region growing
    cv2.floodFill(
        gray.copy(), flood_mask, seed_point, 255,
        loDiff=threshold, upDiff=threshold,
        flags=4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY
    )

    region = np.where(
        flood_mask[1:-1, 1:-1] == 255, 255, 0
    ).astype(np.uint8)

    return region, seed_point
