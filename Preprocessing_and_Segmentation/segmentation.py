import cv2
import numpy as np

from preprocessing_final import validate_image


# 1. Leaf Segmentation using Thresholding
def apply_thresholding(image, threshold_value=150, block_size=21, C=5):
    validate_image(image)

    if not isinstance(block_size, int) or block_size <= 1 or block_size % 2 == 0:
        raise ValueError("Block size must be an odd integer greater than 1")

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    # Global Thresholding
    _, global_mask = cv2.threshold(
        gray, threshold_value, 255, cv2.THRESH_BINARY_INV
    )

    # Otsu Thresholding
    _, otsu_mask = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Adaptive Thresholding
    adaptive_mask = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, block_size, C
    )

    return {
        "Global": global_mask,
        "Otsu": otsu_mask,
        "Adaptive": adaptive_mask
    }


# 2. Improved Leaf Segmentation using GrabCut
def apply_grabcut_segmentation(image, iterations=5, margin=5):
    validate_image(image)

    if not isinstance(iterations, int) or iterations <= 0:
        raise ValueError("Iterations must be a positive integer")

    h, w = image.shape[:2]
    if not isinstance(margin, int) or margin < 1 or 2 * margin >= min(h, w):
        raise ValueError("Invalid margin value")

    # GrabCut in OpenCV expects a BGR image
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    mask = np.zeros((h, w), np.uint8)
    rect = (margin, margin, w - 2 * margin, h - 2 * margin)

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    cv2.grabCut(
        bgr, mask, rect, bgd_model, fgd_model,
        iterations, cv2.GC_INIT_WITH_RECT
    )

    leaf_mask = np.where(
        (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD),
        255, 0
    ).astype(np.uint8)

    # Keep the largest connected foreground component
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        leaf_mask, connectivity=8
    )
    if num_labels > 1:
        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        leaf_mask = np.where(labels == largest_label, 255, 0).astype(np.uint8)

    return leaf_mask


# 3. Save the Selected Leaf Mask
def save_leaf_mask(results, selected_method="Otsu", output_path="leaf_mask.png"):
    if selected_method not in results:
        raise ValueError("Invalid segmentation method")

    selected_mask = results[selected_method]
    if selected_mask is None or selected_mask.ndim != 2:
        raise ValueError("Selected mask must be a grayscale image")

    if not cv2.imwrite(output_path, selected_mask):
        raise ValueError("Could not save leaf mask")

    return selected_mask
