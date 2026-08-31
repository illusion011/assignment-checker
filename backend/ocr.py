import ollama


MODEL = "qwen2.5vl:3b"


def extract_text(image_path):

    response = ollama.chat(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": """
Read all handwritten and printed text in this image.

Transcribe the content as accurately as possible.

Preserve:
- question numbers
- words
- numbers
- equations
- mathematical symbols
- line breaks

Do not describe the appearance of the page.

Return the transcription.
""",
                "images": [image_path],
            }
        ],
    )

    return response["message"]["content"]