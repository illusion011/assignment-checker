import cv2


def remove_lines(input_path, output_path):
    """
    Remove horizontal and vertical ruled/grid lines
    while keeping the handwritten content.
    """

    img = cv2.imread(input_path)

    if img is None:
        raise ValueError(f"Could not read image: {input_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    binary = cv2.threshold(
        gray,
        200,
        255,
        cv2.THRESH_BINARY_INV
    )[1]

    # Horizontal lines
    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (40, 1)
    )

    horizontal_lines = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        horizontal_kernel
    )

    # Vertical lines
    vertical_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (1, 40)
    )

    vertical_lines = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        vertical_kernel
    )

    # Combine lines
    lines = cv2.bitwise_or(
        horizontal_lines,
        vertical_lines
    )

    # Remove lines
    clean = cv2.subtract(
        binary,
        lines
    )

    # Convert back to normal image
    clean = cv2.bitwise_not(clean)

    cv2.imwrite(output_path, clean)

    return output_path