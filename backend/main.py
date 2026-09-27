import os
import uuid
import json
import re
import shutil

import pymupdf as fitz         # PyMuPDF (fitz alias kept for compatibility)
import cv2
import ollama

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from ocr_classifier import OCRClassifier
from assignment_checker import AssignmentChecker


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

LATEST_DIR = os.path.join(
    BASE_DIR,
    "latest"
)

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(LATEST_DIR, exist_ok=True)

MODEL_NAME = "qwen2.5vl:3b"


# ============================================================
# Initialize OCR modules once at startup
# ============================================================

print()
print("=" * 60)
print("Initializing FormatGuard backend...")
print("=" * 60)

classifier = OCRClassifier()
checker = AssignmentChecker()

print("Backend ready.")
print("=" * 60)
print()


# ============================================================
# FastAPI
# ============================================================

app = FastAPI(
    title="FormatGuard — Assignment Analyzer"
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
# Remove ruled / grid lines from image
# ============================================================

def remove_lines(image):
    """
    Remove horizontal and vertical ruled/grid lines
    using morphological operations and inpainting.
    Preserves handwritten content.
    """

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

    # Combine and remove
    lines = cv2.bitwise_or(
        horizontal_lines,
        vertical_lines
    )

    cleaned = cv2.inpaint(
        image,
        lines,
        3,
        cv2.INPAINT_TELEA
    )

    return cleaned


# ============================================================
# Render a PDF page → save original + cleaned PNG
# ============================================================

def render_page(page, job_dir, page_number):
    """
    Render one PDF page at 2.5x scale, remove grid lines,
    and save both original and cleaned images.

    Returns (cleaned_path, original_path).
    cleaned_path is None if the image could not be read.
    """

    matrix = fitz.Matrix(2.5, 2.5)

    pix = page.get_pixmap(
        matrix=matrix,
        alpha=False
    )

    original_path = os.path.join(
        job_dir,
        f"page_{page_number}_original.png"
    )

    pix.save(original_path)

    image = cv2.imread(original_path)

    if image is None:
        return None, original_path

    cleaned = remove_lines(image)

    cleaned_path = os.path.join(
        job_dir,
        f"page_{page_number}_clean.png"
    )

    cv2.imwrite(cleaned_path, cleaned)

    return cleaned_path, original_path


# ============================================================
# Resize image for faster Qwen inference
# ============================================================

def resize_for_qwen(image_path, max_width=800):
    """
    Resize the cleaned page image to max_width pixels wide
    before sending to Qwen. Smaller image = fewer visual
    tokens = significantly faster inference.
    The display image (clean.png) is kept at full resolution.
    """

    img = cv2.imread(image_path)

    if img is None:
        return image_path

    h, w = img.shape[:2]

    if w <= max_width:
        return image_path   # already small enough

    scale   = max_width / w
    new_w   = max_width
    new_h   = int(h * scale)

    resized = cv2.resize(
        img,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )

    qwen_path = image_path.replace("_clean.png", "_qwen.png")

    cv2.imwrite(qwen_path, resized)

    print(
        f"Cover image resized for Qwen: "
        f"{w}x{h} → {new_w}x{new_h}"
    )

    return qwen_path


# ============================================================
# Phase 1: Extract student info from cover page via Qwen
# ============================================================

def extract_student_info(image_path):
    """
    Send the cover page image to the Qwen vision model.
    Extract: name, roll_number, course_name, week.

    Returns (raw_text, student_info_dict).
    """

    # Resize image before sending — reduces visual tokens
    qwen_image_path = resize_for_qwen(image_path, max_width=800)

    print(f"Sending cover page to Qwen: {qwen_image_path}")

    prompt = """Look at this handwritten assignment cover page carefully.

Extract the following information and return ONLY a valid JSON object with these exact keys:

{
  "name": "student full name",
  "roll_number": "roll number or student ID",
  "course_name": "course or subject name",
  "week": "week number or assignment number"
}

Important rules:
1. Return ONLY the JSON object — no explanation, no markdown, no extra text.
2. If a field is not clearly visible, use an empty string "".
3. Do not guess — only extract what is clearly written on the page.
"""

    response = ollama.chat(

        model=MODEL_NAME,

        messages=[
            {
                "role": "user",
                "content": prompt,
                "images": [qwen_image_path]
            }
        ],

        options={
            "temperature": 0.0001,
            "num_ctx":     8192,
            "num_predict": 150      # cap output — JSON reply is < 100 tokens
        }
    )

    raw_text = response["message"]["content"]

    print(f"Qwen response: {raw_text}")

    student_info = _parse_student_info(raw_text)

    return raw_text, student_info


def _parse_student_info(text):
    """
    Robustly parse student info JSON from Qwen's response.
    Handles plain JSON, JSON inside markdown code blocks,
    and JSON embedded inside prose.
    """

    empty = {
        "name": "",
        "roll_number": "",
        "course_name": "",
        "week": ""
    }

    if not text or not text.strip():
        return empty

    # Strip markdown code fences if present
    cleaned = re.sub(r"```(?:json)?", "", text).strip()

    # Attempt 1: parse the whole response as JSON
    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            return {
                "name":        str(data.get("name", "")),
                "roll_number": str(data.get("roll_number", "")),
                "course_name": str(data.get("course_name", "")),
                "week":        str(data.get("week", ""))
            }
    except Exception:
        pass

    # Attempt 2: find the first {...} block
    match = re.search(r"\{.*?\}", cleaned, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group())
            if isinstance(data, dict):
                return {
                    "name":        str(data.get("name", "")),
                    "roll_number": str(data.get("roll_number", "")),
                    "course_name": str(data.get("course_name", "")),
                    "week":        str(data.get("week", ""))
                }
        except Exception:
            pass

    return empty


# ============================================================
# Phase 2: Classify assignment pages via EasyOCR
# ============================================================

def classify_page(image_path, page_number):
    """
    Run OCRClassifier on one assignment page image.
    Returns the classification result dict, or a blank result on error.
    """

    try:

        result = classifier.classify(image_path)

        print(
            f"Page {page_number:02d} | "
            f"Type: {result['type']:<12} | "
            f"OCR: {result['ocr_confidence']:.2f} | "
            f"Words: {result['ocr_words']:>4} | "
            f"Ink: {result['ink_percentage']:>6.2f}%"
        )

        return result

    except Exception as e:

        print(f"OCR error on page {page_number}: {e}")

        return {
            "type": "blank",
            "ocr_words": 0,
            "ocr_characters": 0,
            "ocr_confidence": 0.0,
            "ink_percentage": 0.0
        }


# ============================================================
# Phase 2b: Extract page text via Qwen
# ============================================================

def extract_page_text(image_path, page_number):
    """
    Send an assignment page image to Qwen for full text
    transcription. Returns the extracted text string.

    Uses a small image (400 px) to minimise visual tokens
    and speed up inference significantly.
    """

    qwen_path = resize_for_qwen(image_path, max_width=400)

    print(f"Extracting text from page {page_number} via Qwen...")

    prompt = """Read all handwritten and printed text in this image.

Transcribe the content as accurately as possible.

Preserve:
- question numbers
- words
- numbers
- equations
- mathematical symbols
- line breaks

Do not describe the appearance of the page.

Return the transcription."""

    try:

        response = ollama.chat(

            model=MODEL_NAME,

            messages=[
                {
                    "role": "user",
                    "content": prompt,
                    "images": [qwen_path]
                }
            ],

            options={
                "temperature": 0.0001,
                "num_ctx":     4096,
                "num_predict": 500
            }
        )

        text = response["message"]["content"].strip()

        print(f"Page {page_number} text extracted ({len(text)} chars)")

        return text

    except Exception as e:

        print(f"Qwen text extraction failed on page {page_number}: {e}")

        return "Could not extract text from this page."


# ============================================================
# Phase 3: Qwen page analysis — writing type + solution status
# ============================================================

QWEN_PAGE_ANALYSIS_PROMPT = """You are a document-image analysis system for evaluating student assignment pages.

Your task is to analyze the MAIN ANSWER CONTENT on the provided page.

You must determine TWO things:

1. Whether the answer is HANDWRITTEN, TYPED, MIXED, or BLANK.
2. Whether the problem appears SOLVED or NOT_SOLVED.

==================================================
PART 1 — WRITING TYPE
==================================================

Choose exactly ONE:

HANDWRITTEN
TYPED
MIXED
BLANK

HANDWRITTEN:
The student's main answer/content is predominantly written manually using a pen or pencil.

TYPED:
The student's main answer/content is predominantly typed or digitally printed.

MIXED:
The student's answer contains substantial handwritten AND typed content.

BLANK:
There is no meaningful answer/content.

IMPORTANT:

- Focus on the student's answer, NOT the printed question.
- Ignore printed instructions, headers, page numbers, logos, watermarks, and borders.
- If the question is typed but the student's answer is handwritten, classify as HANDWRITTEN.
- Do not classify neat handwriting as typed.
- Do not classify messy printed text as handwritten.
- Handwritten mathematical equations count as HANDWRITTEN.
- Digitally/typeset mathematical equations count as TYPED.
- Ruled lines and graph-paper lines do not count as handwriting.

==================================================
PART 2 — SOLUTION STATUS
==================================================

Choose exactly ONE:

SOLVED
NOT_SOLVED
BLANK

SOLVED means that the page contains enough of the student's working/answer to reasonably show that the problem has been solved.

NOT_SOLVED means the page contains some answer-related content, but the complete solution is missing or cannot reasonably be considered a completed solution.

Use these rules carefully:

1. ONLY AN OPTION

If the student has written only an option such as:

A
B
C
D

or:

Option A
Answer: B

classify as:

NOT_SOLVED

unless the task itself explicitly asks ONLY for an option/MCQ choice.

2. ONLY A FINAL ANSWER

If the student has written only a final numerical/symbolic answer without the required working or solution steps, classify as:

NOT_SOLVED

Example:

Question:
Solve 2x + 5 = 15.

Student:
x = 5

If there is no supporting work and the assignment expects a solution, classify as:

NOT_SOLVED

3. ONLY ONE WORKING STEP

If the student has written only one intermediate calculation or partial step, but the complete solution is missing, classify as:

NOT_SOLVED

Example:

2x + 5 = 15
2x = 10

with no completion of the solution:

NOT_SOLVED

4. PARTIAL SOLUTION

If the student has started solving the problem but has stopped before reaching a complete/meaningful solution, classify as:

NOT_SOLVED

5. COMPLETE SOLUTION

If the student has shown the necessary working steps and reaches a meaningful final result, classify as:

SOLVED

6. MULTI-STEP PROBLEMS

For problems requiring multiple logical/calculation steps, do not consider a single calculation or intermediate result to be a complete solution.

7. DERIVATIONS

If the question requires a derivation and the student provides only the final formula without the required derivation/work, classify as:

NOT_SOLVED

8. PROOFS

If the question requires a proof and only the final statement is written without the necessary reasoning, classify as:

NOT_SOLVED

9. NUMERICAL PROBLEMS

If the question requires calculations and only the final number is written without the expected working, classify as:

NOT_SOLVED

10. SHORT-ANSWER QUESTIONS

Do NOT automatically classify a short textual answer as NOT_SOLVED.

If the question genuinely requires only a short answer, and the student has provided that answer, classify it as:

SOLVED

11. MULTIPLE QUESTIONS ON ONE PAGE

Evaluate the student's answer content carefully.

If some questions are solved and others are not, classify the page as:

NOT_SOLVED

unless the page clearly contains complete solutions for all questions that are expected to be answered on that page.

12. BLANK PAGE

If there is no meaningful student answer/content:

Writing type = BLANK
Solution status = BLANK

==================================================
IMPORTANT DISTINCTION
==================================================

Do NOT confuse:

"handwritten" with "solved"

A page can be:

HANDWRITTEN + NOT_SOLVED

HANDWRITTEN + SOLVED

TYPED + NOT_SOLVED

TYPED + SOLVED

MIXED + SOLVED

MIXED + NOT_SOLVED

For example:

A handwritten page containing only:
"Answer = 42"

should be:

HANDWRITTEN + NOT_SOLVED

because the writing is handwritten but the solution is incomplete.

==================================================
ANALYSIS PROCEDURE
==================================================

Before producing the answer:

STEP 1:
Identify the student's answer/content region.

STEP 2:
Ignore irrelevant printed material.

STEP 3:
Determine the writing type from the visual characteristics.

STEP 4:
Determine what the question requires.

STEP 5:
Inspect how much of the student's solution/work is actually present.

STEP 6:
Determine whether the student's response represents a complete solution or only an option, final answer, or partial work.

STEP 7:
Return the classification.

==================================================
OUTPUT
==================================================

Return ONLY valid JSON.

Use exactly this structure (replace the placeholder values with your actual analysis):

{
  "writing_type": "<WRITING_TYPE>",
  "solution_status": "<SOLUTION_STATUS>",
  "confidence": <NUMBER_0_TO_100>,
  "reason": "<YOUR_ONE_SENTENCE_REASON>"
}

Replace <WRITING_TYPE> with one of: HANDWRITTEN, TYPED, MIXED, BLANK
Replace <SOLUTION_STATUS> with one of: SOLVED, NOT_SOLVED, BLANK
Replace <NUMBER_0_TO_100> with your confidence as an integer (0 to 100)
Replace <YOUR_ONE_SENTENCE_REASON> with one short sentence explaining your decision

CRITICAL: Do NOT default to HANDWRITTEN. Analyze the image carefully.
If text has consistent font, uniform letter size, and perfect alignment, it is TYPED.
If text has stroke variation, irregular shapes, and pen/pencil marks, it is HANDWRITTEN.

Do not add any other text outside the JSON."""


def _parse_qwen_analysis(text):
    """
    Robustly parse the Qwen page-analysis JSON response.

    Returns a dict with keys:
        writing_type     : str
        solution_status  : str
        confidence       : int
        reason           : str
    """

    empty = {
        "writing_type":    "BLANK",
        "solution_status": "BLANK",
        "confidence":      0,
        "reason":          ""
    }

    if not text or not text.strip():
        return empty

    # Strip markdown code fences if present
    cleaned = re.sub(r"```(?:json)?", "", text).strip()

    # Attempt 1: parse the whole response as JSON
    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            return _normalise_analysis(data)
    except Exception:
        pass

    # Attempt 2: find the first {...} block
    match = re.search(r"\{.*?\}", cleaned, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group())
            if isinstance(data, dict):
                return _normalise_analysis(data)
        except Exception:
            pass

    # Attempt 3: extract labels from raw text
    upper = cleaned.upper()

    writing_type = "BLANK"
    for wt in ["HANDWRITTEN", "TYPED", "MIXED", "BLANK"]:
        if wt in upper:
            writing_type = wt
            break

    solution_status = "BLANK"
    for ss in ["NOT_SOLVED", "SOLVED", "BLANK"]:
        if ss in upper:
            solution_status = ss
            break

    return {
        "writing_type":    writing_type,
        "solution_status": solution_status,
        "confidence":      0,
        "reason":          "Parsed from raw text (JSON parse failed)."
    }


def _normalise_analysis(data):
    """Normalise and validate the parsed analysis dict."""

    valid_wt = {"HANDWRITTEN", "TYPED", "MIXED", "BLANK"}
    valid_ss = {"SOLVED", "NOT_SOLVED", "BLANK"}

    wt = str(data.get("writing_type", "BLANK")).upper().strip()
    ss = str(data.get("solution_status", "BLANK")).upper().strip()

    return {
        "writing_type":    wt if wt in valid_wt else "BLANK",
        "solution_status": ss if ss in valid_ss else "BLANK",
        "confidence":      int(data.get("confidence", 0)),
        "reason":          str(data.get("reason", ""))
    }


def classify_writing_modality(image_path, page_number):
    """
    Send a page image to Qwen for comprehensive analysis.

    Returns a dict:
        writing_type     : HANDWRITTEN | TYPED | MIXED | BLANK
        solution_status  : SOLVED | NOT_SOLVED | BLANK
        confidence       : int (0–100)
        reason           : str
    """

    qwen_path = resize_for_qwen(image_path, max_width=600)

    print(
        f"Qwen page analysis for page {page_number}..."
    )

    try:

        response = ollama.chat(

            model=MODEL_NAME,

            messages=[
                {
                    "role": "user",
                    "content": QWEN_PAGE_ANALYSIS_PROMPT,
                    "images": [qwen_path]
                }
            ],

            options={
                "temperature": 0.0001,
                "num_ctx":     8192,
                "num_predict": 200
            }
        )

        raw = response["message"]["content"].strip()

        print(f"Qwen analysis raw (page {page_number}): {raw}")

        result = _parse_qwen_analysis(raw)

        print(
            f"Page {page_number:02d} | "
            f"Writing: {result['writing_type']:<12} | "
            f"Solution: {result['solution_status']:<12} | "
            f"Confidence: {result['confidence']}%"
        )

        return result

    except Exception as e:

        print(
            f"Qwen page analysis failed on page {page_number}: {e}"
        )

        return {
            "writing_type":    "BLANK",
            "solution_status": "BLANK",
            "confidence":      0,
            "reason":          f"Analysis failed: {e}"
        }


# ============================================================
# POST /analyze
# ============================================================

@app.post("/analyze")
async def analyze_pdf(
    file: UploadFile = File(...)
):
    """
    Two-phase PDF analysis:

    Phase 1  —  Page 1 (Cover Page)
        Uses Qwen vision model to extract student info:
        name, roll_number, course_name, week.

    Phase 2  —  Pages 2+ (Assignment Pages)
        Uses EasyOCR to classify each page as
        handwritten / typed / blank, then runs
        AssignmentChecker for a final verdict:
        Handwritten / Typed / Not Solved / Blank.
    """

    # -----------------------------------------
    # Create unique job folder
    # -----------------------------------------

    job_id = str(uuid.uuid4())

    job_dir = os.path.join(
        UPLOAD_DIR,
        job_id
    )

    os.makedirs(job_dir, exist_ok=True)

    # -----------------------------------------
    # Save uploaded PDF
    # -----------------------------------------

    pdf_path = os.path.join(job_dir, "input.pdf")

    contents = await file.read()

    if not contents:
        return {
            "success": False,
            "error":   "The uploaded file is empty. "
                       "Please re-select the PDF and try again."
        }

    with open(pdf_path, "wb") as f:
        f.write(contents)

    print()
    print("=" * 60)
    print(f"PDF    : {file.filename}")
    print(f"Size   : {len(contents)} bytes")
    print(f"Job ID : {job_id}")
    print("=" * 60)

    # -----------------------------------------
    # Open PDF
    # -----------------------------------------

    doc = fitz.open(pdf_path)
    total_pages = len(doc)

    print(f"Total pages: {total_pages}")

    # ==========================================================
    # Phase 1: Cover Page (Page 1) — Qwen extraction
    # ==========================================================

    cover_page_result = None

    student_info = {
        "name": "",
        "roll_number": "",
        "course_name": "",
        "week": ""
    }

    if total_pages >= 1:

        print()
        print("-" * 60)
        print("Phase 1: Cover Page — Qwen")
        print("-" * 60)

        page1 = doc[0]

        cleaned_path, _ = render_page(
            page1,
            job_dir,
            1
        )

        if cleaned_path:

            try:

                raw_text, student_info = extract_student_info(
                    cleaned_path
                )

                # Qwen page analysis for cover page
                cover_analysis = classify_writing_modality(
                    cleaned_path, 1
                )

                cover_page_result = {
                    "page_number":      1,
                    "image_url":        f"/page/{job_id}/1",
                    "raw_text":         raw_text,
                    "writing_type":     cover_analysis["writing_type"],
                    "solution_status":  cover_analysis["solution_status"],
                    "qwen_confidence":  cover_analysis["confidence"],
                    "qwen_reason":      cover_analysis["reason"]
                }

                # ------------------------------------------
                # Validate: name and roll_number are required
                # ------------------------------------------

                missing_fields = []

                if not student_info.get("name", "").strip():
                    missing_fields.append("Student Name")

                if not student_info.get("roll_number", "").strip():
                    missing_fields.append("Roll Number")

                if missing_fields:

                    doc.close()

                    error_msg = (
                        f"{' and '.join(missing_fields)} "
                        f"not found on the cover page."
                    )

                    print(f"STOPPED: {error_msg}")

                    return {
                        "success": False,
                        "error":   error_msg
                    }

                # ------------------------------------------
                # Save latest PDF per student (by roll no)
                # ------------------------------------------

                roll = student_info["roll_number"].strip()

                latest_pdf_path = os.path.join(
                    LATEST_DIR,
                    f"{roll}.pdf"
                )

                with open(latest_pdf_path, "wb") as f:
                    f.write(contents)

                print(f"Saved latest PDF for {roll}")

            except Exception as e:

                print(f"Cover page Qwen extraction failed: {e}")

                doc.close()

                return {
                    "success": False,
                    "error":   "Cover page extraction failed. "
                               "Could not read student information."
                }

        else:

            print("Could not render cover page.")

            doc.close()

            return {
                "success": False,
                "error":   "Could not render the cover page. "
                           "Please upload a valid PDF."
            }

    # ==========================================================
    # Phase 2: Assignment Pages (2+) — EasyOCR classification
    # ==========================================================

    assignment_pages = []   # full data for frontend
    page_results = []       # classification dicts for AssignmentChecker

    if total_pages >= 2:

        print()
        print("-" * 60)
        print("Phase 2: Assignment Pages — EasyOCR")
        print("-" * 60)

        for index in range(1, total_pages):   # doc[1], doc[2], ...

            page_number = index + 1
            page = doc[index]

            print(f"Processing page {page_number}/{total_pages}")

            cleaned_path, _ = render_page(
                page,
                job_dir,
                page_number
            )

            if cleaned_path:

                result = classify_page(cleaned_path, page_number)

                # Qwen page analysis — writing type + solution status
                qwen_analysis = classify_writing_modality(
                    cleaned_path, page_number
                )

                # Extract text via Qwen (skip blank pages)
                if result["type"] != "blank":
                    extracted_text = extract_page_text(
                        cleaned_path, page_number
                    )
                else:
                    extracted_text = ""

            else:

                print(f"Could not render page {page_number}")

                result = {
                    "type": "blank",
                    "ocr_words": 0,
                    "ocr_characters": 0,
                    "ocr_confidence": 0.0,
                    "ink_percentage": 0.0
                }

                qwen_analysis = {
                    "writing_type":    "BLANK",
                    "solution_status": "BLANK",
                    "confidence":      0,
                    "reason":          ""
                }

                extracted_text = ""

            page_results.append(result)

            assignment_pages.append({
                "page_number":      page_number,
                "type":             result["type"],
                "ocr_confidence":   result["ocr_confidence"],
                "ocr_words":        result["ocr_words"],
                "ocr_characters":   result["ocr_characters"],
                "ink_percentage":   result["ink_percentage"],
                "writing_type":     qwen_analysis["writing_type"],
                "solution_status":  qwen_analysis["solution_status"],
                "qwen_confidence":  qwen_analysis["confidence"],
                "qwen_reason":      qwen_analysis["reason"],
                "extracted_text":   extracted_text
            })

    # -----------------------------------------
    # Close PDF
    # -----------------------------------------

    doc.close()

    # ==========================================================
    # Assignment Checker — final verdict
    # ==========================================================

    summary = None
    assignment_verdict = "No Assignment Pages"

    if page_results:

        summary = checker.check(page_results)
        assignment_verdict = summary["status"]

    # -----------------------------------------
    # Log result
    # -----------------------------------------

    print()
    print("=" * 60)
    print(f"Name       : {student_info.get('name', '')}")
    print(f"Roll No    : {student_info.get('roll_number', '')}")
    print(f"Course     : {student_info.get('course_name', '')}")
    print(f"Week       : {student_info.get('week', '')}")
    print(f"Verdict    : {assignment_verdict}")
    print("=" * 60)
    print()

    # -----------------------------------------
    # Return combined response
    # -----------------------------------------

    return {
        "success":            True,
        "job_id":             job_id,
        "total_pages":        total_pages,
        "student_info":       student_info,
        "cover_page":         cover_page_result,
        "assignment_verdict": assignment_verdict,
        "assignment_pages":   assignment_pages,
        "summary":            summary
    }


# ============================================================
# GET /page/{job_id}/{page_number}  —  Serve page image
# ============================================================

@app.get("/page/{job_id}/{page_number}")
def get_page_image(
    job_id: str,
    page_number: int
):

    image_path = os.path.join(
        UPLOAD_DIR,
        job_id,
        f"page_{page_number}_clean.png"
    )

    if not os.path.exists(image_path):
        return {"error": "Image not found"}

    return FileResponse(
        image_path,
        media_type="image/png"
    )


# ============================================================
# DELETE /cleanup/{job_id}  —  Delete job folder
# ============================================================

@app.delete("/cleanup/{job_id}")
def cleanup_job(job_id: str):

    job_dir = os.path.join(UPLOAD_DIR, job_id)

    # Security: ensure path stays inside uploads/
    upload_root = os.path.abspath(UPLOAD_DIR)
    target_dir  = os.path.abspath(job_dir)

    if not target_dir.startswith(upload_root + os.sep):
        return {
            "success": False,
            "message": "Invalid job ID."
        }

    if os.path.exists(job_dir):

        try:

            shutil.rmtree(job_dir)

            print(f"Deleted job folder: {job_dir}")

            return {
                "success": True,
                "job_id":  job_id,
                "message": "Job folder deleted."
            }

        except Exception as e:

            return {
                "success": False,
                "job_id":  job_id,
                "message": str(e)
            }

    return {
        "success": True,
        "job_id":  job_id,
        "message": "Job folder already deleted."
    }


# ============================================================
# GET /  —  Health check
# ============================================================

@app.get("/")
def root():

    return {
        "status":  "running",
        "model":   MODEL_NAME,
        "message": "FormatGuard Assignment Analyzer backend is running."
    }