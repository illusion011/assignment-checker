import sys
import ollama


# ============================================================
# Configuration
# ============================================================

MODEL_NAME = "qwen2.5vl:3b"


# ============================================================
# Qwen Handwriting / Typed Detection
# ============================================================

def detect_page(image_path):

    print()
    print("=" * 60)
    print("QWEN HANDWRITING DETECTION TEST")
    print("=" * 60)

    print()
    print(f"Image: {image_path}")
    print()
    print("Sending image to Qwen...")


    prompt = """
Analyze this page visually.

Analyze this image and determine whether the actual document content is
HANDWRITTEN, TYPED, or BLANK.

IMPORTANT:

The image may be a screenshot, scan, photograph, PDF page, spreadsheet,
or document.

Ignore all application/interface elements such as:
- toolbars
- menus
- buttons
- row numbers
- column letters
- borders
- spreadsheet controls
- browser/interface elements

Do not classify the image based on the interface.

Focus ONLY on the actual textual/document content.

Determine whether the CONTENT itself was produced by:
- handwriting with a pen/pencil
OR
- typing/computer-generated text.

Look at:
- character shapes
- stroke consistency
- character size
- spacing
- alignment
- natural variation between characters
- handwriting irregularities
- consistency of computer-generated fonts

If the actual content is clearly computer-generated, return TYPED.

If the actual content is clearly written by hand, return HANDWRITTEN.

If there is no meaningful textual content, return BLANK.

Return EXACTLY:

TYPE: HANDWRITTEN
HANDWRITTEN_SCORE: 95
TYPED_SCORE: 5
REASON: short explanation

OR

TYPE: TYPED
HANDWRITTEN_SCORE: 5
TYPED_SCORE: 95
REASON: short explanation

OR

TYPE: BLANK
HANDWRITTEN_SCORE: 0
TYPED_SCORE: 0
REASON: Page is blank
"""


    try:

        response = ollama.chat(

            model=MODEL_NAME,

            messages=[

                {
                    "role": "user",

                    "content": prompt,

                    "images": [
                        image_path
                    ]
                }

            ],

            options={
                "temperature": 0
            }
        )


        result = response["message"]["content"].strip()


        print()
        print("-" * 60)
        print("QWEN RESPONSE")
        print("-" * 60)

        print(result)

        print("-" * 60)


        return result


    except Exception as e:

        print()
        print("=" * 60)
        print("ERROR")
        print("=" * 60)

        print(e)

        return None


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    if len(sys.argv) != 2:

        print()
        print("Usage:")

        print(
            'python handwriting_test.py "image_path"'
        )

        print()

        sys.exit(1)


    image_path = sys.argv[1]


    detect_page(
        image_path
    )