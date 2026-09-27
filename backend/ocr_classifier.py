import easyocr
import cv2
import numpy as np


class OCRClassifier:

    # Typed if average OCR confidence >= 70%
    OCR_THRESHOLD = 0.70

    # Blank if ink percentage < 0.50%
    BLANK_THRESHOLD = 0.50

    def __init__(self):

        print("Loading EasyOCR reader...")

        self.reader = easyocr.Reader(
            ["en"],
            gpu=True
        )

        print("EasyOCR reader ready.")

    # ----------------------------------------------------------

    def classify(self, image_path):
        """
        Classify a single page image.

        Returns a dict:
            type            : "blank" | "handwritten" | "typed"
            ocr_words       : int
            ocr_characters  : int
            ocr_confidence  : float (0.0 – 1.0)
            ink_percentage  : float
        """

        image = cv2.imread(image_path)

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        _, thresh = cv2.threshold(
            gray,
            200,
            255,
            cv2.THRESH_BINARY_INV
        )

        ink_percentage = (
            np.count_nonzero(thresh) / thresh.size
        ) * 100

        # --------------------------------------------------
        # Blank page
        # --------------------------------------------------

        if ink_percentage < self.BLANK_THRESHOLD:

            return {
                "type": "blank",
                "ocr_words": 0,
                "ocr_characters": 0,
                "ocr_confidence": 0.0,
                "ink_percentage": float(round(ink_percentage, 2))
            }

        # --------------------------------------------------
        # Run OCR
        # --------------------------------------------------

        result = self.reader.readtext(image_path)

        words = 0
        characters = 0
        confidence = 0.0
        text_lines = []

        for item in result:

            text = item[1].strip()

            if text:
                text_lines.append(text)

            words += len(text.split())
            characters += len(text)
            confidence += float(item[2])

        if len(result) > 0:
            confidence /= len(result)
        else:
            confidence = 0.0

        extracted_text = "\n".join(text_lines)

        # --------------------------------------------------
        # Page classification
        # --------------------------------------------------

        if confidence < self.OCR_THRESHOLD:
            page_type = "handwritten"
        else:
            page_type = "typed"

        return {
            "type": page_type,
            "ocr_words": int(words),
            "ocr_characters": int(characters),
            "ocr_confidence": float(round(confidence, 2)),
            "ink_percentage": float(round(ink_percentage, 2)),
            "extracted_text": extracted_text
        }
