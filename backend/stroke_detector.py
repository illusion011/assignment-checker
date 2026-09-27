import cv2
import numpy as np
import sys
import os


# ============================================================
# Load image
# ============================================================

def load_image(image_path):

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError(
            f"Could not read image: {image_path}"
        )

    return image


# ============================================================
# Convert page into ink/stroke mask
# ============================================================

def get_ink_mask(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # Binary image
    _, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    return binary


# ============================================================
# Detect connected components
# ============================================================

def get_components(binary):

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary,
        connectivity=8
    )

    components = []

    for i in range(1, num_labels):

        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]

        width = stats[i, cv2.CC_STAT_WIDTH]
        height = stats[i, cv2.CC_STAT_HEIGHT]

        area = stats[i, cv2.CC_STAT_AREA]

        # Ignore tiny noise
        if area < 20:
            continue

        # Ignore extremely large objects
        if width > binary.shape[1] * 0.8:
            continue

        if height > binary.shape[0] * 0.5:
            continue

        components.append({
            "x": x,
            "y": y,
            "width": width,
            "height": height,
            "area": area
        })

    return components


# ============================================================
# Calculate component consistency
# ============================================================

def calculate_consistency(components):

    if len(components) < 5:

        return {
            "component_count": len(components),
            "width_variation": None,
            "height_variation": None,
            "area_variation": None
        }

    widths = np.array([
        c["width"]
        for c in components
    ])

    heights = np.array([
        c["height"]
        for c in components
    ])

    areas = np.array([
        c["area"]
        for c in components
    ])

    # Coefficient of variation
    width_cv = np.std(widths) / max(np.mean(widths), 1)

    height_cv = np.std(heights) / max(np.mean(heights), 1)

    area_cv = np.std(areas) / max(np.mean(areas), 1)

    return {
        "component_count": len(components),
        "width_variation": width_cv,
        "height_variation": height_cv,
        "area_variation": area_cv
    }


# ============================================================
# Analyze page
# ============================================================

def analyze_page(image_path):

    image = load_image(image_path)

    binary = get_ink_mask(image)

    components = get_components(binary)

    consistency = calculate_consistency(
        components
    )

    return consistency


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    if len(sys.argv) != 2:

        print()
        print(
            "Usage:"
        )

        print(
            "python stroke_detector.py <image_path>"
        )

        print()

        sys.exit(1)


    image_path = sys.argv[1]

    if not os.path.exists(image_path):

        print(
            f"File not found: {image_path}"
        )

        sys.exit(1)


    print()
    print("=" * 60)
    print("STROKE / CHARACTER CONSISTENCY TEST")
    print("=" * 60)

    print()
    print(
        f"Image: {image_path}"
    )

    result = analyze_page(
        image_path
    )

    print()
    print("-" * 60)

    print(
        f"Detected components : "
        f"{result['component_count']}"
    )

    print(
        f"Width variation     : "
        f"{result['width_variation']}"
    )

    print(
        f"Height variation    : "
        f"{result['height_variation']}"
    )

    print(
        f"Area variation      : "
        f"{result['area_variation']}"
    )

    print("-" * 60)

    print()
    print(
        "No classification is made yet."
    )

    print(
        "We first need to test these values on"
    )

    print(
        "handwritten and typed pages."
    )

    print()