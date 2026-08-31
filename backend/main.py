import os
import uuid
import shutil

import fitz                  # PyMuPDF
import cv2
import ollama

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse


# ============================================================
# Configuration
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

UPLOAD_DIR = os.path.join(
    BASE_DIR,
    "uploads"
)

os.makedirs(
    UPLOAD_DIR,
    exist_ok=True
)

MODEL_NAME = "qwen2.5vl:3b"


# ============================================================
# FastAPI
# ============================================================

app = FastAPI(
    title="PDF OCR Analyzer"
)


# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# Remove ruled / grid lines
# ============================================================

def remove_lines(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY_INV,
        15,
        10
    )

    # Horizontal lines
    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (40, 1)
    )

    horizontal_lines = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        horizontal_kernel,
        iterations=1
    )

    # Vertical lines
    vertical_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (1, 40)
    )

    vertical_lines = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        vertical_kernel,
        iterations=1
    )

    # Combine lines
    lines = cv2.bitwise_or(
        horizontal_lines,
        vertical_lines
    )

    # Remove lines
    cleaned = cv2.inpaint(
        image,
        lines,
        3,
        cv2.INPAINT_TELEA
    )

    return cleaned


# ============================================================
# OCR using Python Ollama library
# ============================================================

def run_ocr(image_path):

    print(
        f"Sending page to Qwen: {image_path}"
    )

    prompt = """
Read the handwritten content in this image carefully.

Transcribe everything written on the page.

Important instructions:

1. Preserve question numbers.
2. Preserve mathematical equations.
3. Preserve mathematical symbols as accurately as possible.
4. Preserve the order of the content.
5. Do not describe the image.
6. Do not summarize the content.
7. Do not add explanations.
8. Return only the transcription.
9. If something is unclear, make your best attempt.
10. Do not return @@@@@ as the answer.
"""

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

            "temperature": 0.0001,

            "num_ctx": 8192
        }
    )

    return response["message"]["content"]


# ============================================================
# Text Analysis
# ============================================================

def analyze_text(text):

    cleaned = text.strip()

    # Blank page
    if not cleaned:

        return {

            "status": "Blank",

            "word_count": 0,

            "character_count": 0
        }

    # Page contains content
    return {

        "status": "Has Content",

        "word_count": len(
            cleaned.split()
        ),

        "character_count": len(
            cleaned
        )
    }


# ============================================================
# Analyze PDF
# ============================================================

@app.post("/analyze")
async def analyze_pdf(
    file: UploadFile = File(...)
):

    # -----------------------------------------
    # Create unique job ID
    # -----------------------------------------

    job_id = str(
        uuid.uuid4()
    )

    job_dir = os.path.join(
        UPLOAD_DIR,
        job_id
    )

    os.makedirs(
        job_dir,
        exist_ok=True
    )

    # -----------------------------------------
    # Save uploaded PDF
    # -----------------------------------------

    pdf_path = os.path.join(
        job_dir,
        "input.pdf"
    )

    contents = await file.read()

    with open(
        pdf_path,
        "wb"
    ) as f:

        f.write(contents)

    print()
    print("=" * 60)
    print(
        f"PDF: {file.filename}"
    )
    print(
        f"Job ID: {job_id}"
    )
    print("=" * 60)

    # -----------------------------------------
    # Open PDF
    # -----------------------------------------

    doc = fitz.open(
        pdf_path
    )

    total_pages = len(doc)

    pages = []

    # ========================================================
    # Process every page
    # ========================================================

    for index, page in enumerate(doc):

        page_number = index + 1

        print()
        print(
            f"Processing page "
            f"{page_number}/{total_pages}"
        )

        # -----------------------------------------
        # Render PDF page
        # -----------------------------------------

        matrix = fitz.Matrix(
            2.5,
            2.5
        )

        pix = page.get_pixmap(
            matrix=matrix,
            alpha=False
        )

        # -----------------------------------------
        # Save original page image
        # -----------------------------------------

        original_path = os.path.join(
            job_dir,
            f"page_{page_number}_original.png"
        )

        pix.save(
            original_path
        )

        # -----------------------------------------
        # Read image
        # -----------------------------------------

        image = cv2.imread(
            original_path
        )

        if image is None:

            print(
                f"Could not read page "
                f"{page_number}"
            )

            pages.append({

                "page_number":
                    page_number,

                "text":
                    "Could not process this page.",

                "status":
                    "Processing Error",

                "word_count":
                    0,

                "character_count":
                    0,

                "image_url":
                    f"/page/{job_id}/{page_number}"
            })

            continue

        # -----------------------------------------
        # Remove ruled/grid lines
        # -----------------------------------------

        cleaned = remove_lines(
            image
        )

        # -----------------------------------------
        # Save cleaned image
        # -----------------------------------------

        cleaned_path = os.path.join(
            job_dir,
            f"page_{page_number}_clean.png"
        )

        cv2.imwrite(
            cleaned_path,
            cleaned
        )

        # -----------------------------------------
        # OCR
        # -----------------------------------------

        try:

            text = run_ocr(
                cleaned_path
            )

            print(
                f"OCR completed for "
                f"page {page_number}"
            )

        except Exception as e:

            print(
                f"OCR error on page "
                f"{page_number}: {e}"
            )

            text = (
                "OCR failed for this page.\n\n"
                f"Error: {str(e)}"
            )

        # -----------------------------------------
        # Analyze OCR text
        # -----------------------------------------

        analysis = analyze_text(
            text
        )

        # -----------------------------------------
        # Store complete result
        # -----------------------------------------

        pages.append({

            "page_number":
                page_number,

            "text":
                text,

            "status":
                analysis["status"],

            "word_count":
                analysis["word_count"],

            "character_count":
                analysis["character_count"],

            "image_url":
                f"/page/{job_id}/{page_number}"
        })

    # -----------------------------------------
    # Close PDF
    # -----------------------------------------

    doc.close()

    print()
    print("=" * 60)
    print(
        f"Analysis completed: "
        f"{total_pages} pages"
    )
    print("=" * 60)

    # -----------------------------------------
    # Return results
    # -----------------------------------------

    return {

        "success":
            True,

        "job_id":
            job_id,

        "total_pages":
            total_pages,

        "pages":
            pages
    }


# ============================================================
# Serve processed page image
# ============================================================

@app.get(
    "/page/{job_id}/{page_number}"
)
def get_page_image(
    job_id: str,
    page_number: int
):

    image_path = os.path.join(

        UPLOAD_DIR,

        job_id,

        f"page_{page_number}_clean.png"
    )

    if not os.path.exists(
        image_path
    ):

        return {

            "error":
                "Image not found"
        }

    return FileResponse(

        image_path,

        media_type="image/png"
    )


# ============================================================
# Cleanup entire job folder
# ============================================================

@app.delete(
    "/cleanup/{job_id}"
)
def cleanup_job(
    job_id: str
):

    job_dir = os.path.join(
        UPLOAD_DIR,
        job_id
    )

    # -----------------------------------------
    # Security check
    # -----------------------------------------

    upload_root = os.path.abspath(
        UPLOAD_DIR
    )

    target_dir = os.path.abspath(
        job_dir
    )

    if not target_dir.startswith(
        upload_root + os.sep
    ):

        return {

            "success":
                False,

            "message":
                "Invalid job ID."
        }

    # -----------------------------------------
    # Delete entire job folder
    # -----------------------------------------

    if os.path.exists(
        job_dir
    ):

        try:

            shutil.rmtree(
                job_dir
            )

            print(
                f"Deleted job folder: "
                f"{job_dir}"
            )

            return {

                "success":
                    True,

                "job_id":
                    job_id,

                "message":
                    "Entire job folder deleted."
            }

        except Exception as e:

            print(
                f"Cleanup error: {e}"
            )

            return {

                "success":
                    False,

                "job_id":
                    job_id,

                "message":
                    str(e)
            }

    # -----------------------------------------
    # Folder already deleted
    # -----------------------------------------

    return {

        "success":
            True,

        "job_id":
            job_id,

        "message":
            "Job folder already deleted."
    }


# ============================================================
# Health check
# ============================================================

@app.get("/")
def root():

    return {

        "status":
            "running",

        "model":
            MODEL_NAME,

        "message":
            "PDF OCR Analyzer backend is running."
    }