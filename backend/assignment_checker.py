class AssignmentChecker:

    # Average OCR confidence threshold: above = Typed
    OCR_TYPED_THRESHOLD = 0.70

    def check(self, pages):
        """
        Evaluate assignment pages (page 2 onwards) and return a verdict.

        Parameters
        ----------
        pages : list of dicts
            Each dict is the output of OCRClassifier.classify():
                type, ocr_words, ocr_characters, ocr_confidence, ink_percentage

        Returns
        -------
        dict:
            status              : "Blank" | "Typed" | "Handwritten" | "Not Solved"
            total_pages         : int
            typed_pages         : int
            handwritten_pages   : int
            blank_pages         : int
            total_words         : int
            total_characters    : int
            average_confidence  : float
        """

        # Only check up to the first 7 pages
        pages = pages[:7]

        typed = 0
        handwritten = 0
        blank = 0

        total_words = 0
        total_characters = 0
        total_confidence = 0.0

        for page in pages:

            total_words += page["ocr_words"]
            total_characters += page["ocr_characters"]

            if page["type"] == "typed":
                typed += 1

            elif page["type"] == "handwritten":
                handwritten += 1

            else:
                blank += 1

            total_confidence += page["ocr_confidence"]

        total_pages = len(pages)
        non_blank_pages = total_pages - blank

        if non_blank_pages > 0:
            average_confidence = total_confidence / non_blank_pages
        else:
            average_confidence = 0.0

        # ==========================================================
        # Decision Priority:
        #   Blank → Typed → >6 HW Pages → Content Rules → Not Solved
        # ==========================================================

        if blank == total_pages:

            status = "Blank"

        elif average_confidence >= self.OCR_TYPED_THRESHOLD:

            status = "Typed"

        elif handwritten > 5:

            status = "Handwritten"

        else:

            not_solved = False

            # -----------------------------
            # Exactly one handwritten page
            # -----------------------------
            if handwritten == 1:

                if (
                    total_words < 70
                    and total_characters < 150
                ):
                    not_solved = True

            # -----------------------------
            # Exactly two handwritten pages
            # -----------------------------
            elif handwritten == 2:

                if (
                    total_words < 100
                    or total_characters < 180
                ):
                    not_solved = True

            # -----------------------------
            # Three to six handwritten pages
            # Majority must have ≥50 words or ≥90 chars
            # -----------------------------
            elif handwritten >= 3:

                good_pages = 0

                for page in pages:

                    if page["type"] == "handwritten":

                        if (
                            page["ocr_words"] >= 50
                            or page["ocr_characters"] >= 90
                        ):
                            good_pages += 1

                required_good_pages = (handwritten // 2) + 1

                if good_pages < required_good_pages:
                    not_solved = True

            else:

                not_solved = True

            if not_solved:
                status = "Not Solved"
            else:
                status = "Handwritten"

        return {
            "status": status,
            "total_pages": total_pages,
            "typed_pages": typed,
            "handwritten_pages": handwritten,
            "blank_pages": blank,
            "total_words": total_words,
            "total_characters": total_characters,
            "average_confidence": round(average_confidence, 2)
        }
