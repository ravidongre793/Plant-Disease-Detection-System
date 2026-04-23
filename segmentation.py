"""
segmentation.py — Highlight diseased regions on a plant leaf
==============================================================
Uses OpenCV to:
  1. Detect the leaf region (exclude background)
  2. Find healthy (green) areas using HSV color space
  3. Mark non-green areas as diseased
  4. Overlay red color on diseased regions

Usage: python segmentation.py --image path/to/leaf.jpg
"""

import os
import argparse
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def segment_diseased_region(image_path):
    """Detect and highlight diseased regions on a leaf image."""

    # Step 1: Read the image
    image = cv2.imread(image_path)
    original_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Step 2: Convert to HSV color space
    # HSV separates color (Hue) from brightness (Value), making it
    # easier to detect green vs non-green areas
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Step 3: Create a mask for the leaf (exclude white/gray background)
    # Background has low saturation, leaf has higher saturation
    lower_leaf = np.array([0, 20, 20])
    upper_leaf = np.array([180, 255, 245])
    mask_leaf = cv2.inRange(hsv, lower_leaf, upper_leaf)

    # Clean up leaf mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask_leaf = cv2.morphologyEx(mask_leaf, cv2.MORPH_CLOSE, kernel)
    mask_leaf = cv2.morphologyEx(mask_leaf, cv2.MORPH_OPEN, kernel)

    # Step 4: Create a mask for healthy (green) areas
    lower_green = np.array([25, 40, 40])
    upper_green = np.array([80, 255, 255])
    mask_green = cv2.inRange(hsv, lower_green, upper_green)

    # Step 5: Diseased = leaf area that is NOT green
    mask_not_green = cv2.bitwise_not(mask_green)
    mask_diseased = cv2.bitwise_and(mask_not_green, mask_leaf)

    # Clean up diseased mask
    kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_diseased = cv2.morphologyEx(mask_diseased, cv2.MORPH_OPEN, kernel_small)
    mask_diseased = cv2.morphologyEx(mask_diseased, cv2.MORPH_CLOSE, kernel_small)

    # Step 6: Overlay red color on diseased areas
    highlighted = original_rgb.copy()
    red_overlay = np.zeros_like(original_rgb)
    red_overlay[:, :, 0] = 255  # Red channel

    # Blend red overlay with original image on diseased pixels
    diseased_pixels = mask_diseased > 0
    highlighted[diseased_pixels] = cv2.addWeighted(
        original_rgb, 0.6, red_overlay, 0.4, 0
    )[diseased_pixels]

    # Draw contours around diseased regions
    contours, _ = cv2.findContours(mask_diseased, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) > 500]
    cv2.drawContours(highlighted, contours, -1, (255, 0, 0), 2)

    return original_rgb, mask_diseased, highlighted


def show_results(original, mask, highlighted):
    """Display 3-panel segmentation result."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(original)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    axes[1].imshow(mask, cmap="gray")
    axes[1].set_title("Disease Mask")
    axes[1].axis("off")

    axes[2].imshow(highlighted)
    axes[2].set_title("Diseased Region Highlighted")
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig("segmentation_result.png", dpi=150)
    print("[INFO] Result saved to 'segmentation_result.png'")
    plt.close()


# --- Main ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to leaf image")
    args = parser.parse_args()

    original, mask, highlighted = segment_diseased_region(args.image)

    # Calculate diseased area percentage
    total = mask.shape[0] * mask.shape[1]
    diseased = np.sum(mask > 0)
    percentage = (diseased / total) * 100

    print(f"Diseased Area: {percentage:.2f}%")
    show_results(original, mask, highlighted)
