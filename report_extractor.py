import google.generativeai as genai
import base64
import json
import re
import fitz  # PyMuPDF


DISEASES = ['Diabetes', 'Hypertension', 'Infection', 'Pain', 'Heart Disease']

PARAM_RANGES = {
    'age': (18, 85),
    'weight': (40, 120),
    'blood_pressure': (90, 180),
    'glucose': (70, 300),
    'kidney_function': (0.3, 1.0),
    'liver_function': (0.3, 1.0),
}


def pdf_to_base64_image(pdf_bytes: bytes) -> str:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    page = doc[0]
    mat = fitz.Matrix(2.0, 2.0)
    pix = page.get_pixmap(matrix=mat)
    img_bytes = pix.tobytes("jpeg")
    doc.close()
    return base64.b64encode(img_bytes).decode("utf-8")


def image_to_base64(image_bytes: bytes) -> str:
    return base64.b64encode(image_bytes).decode("utf-8")


def extract_from_report(file_bytes: bytes, file_type: str) -> dict:
    if file_type == 'pdf':
        b64_data = pdf_to_base64_image(file_bytes)
        mime_type = 'image/jpeg'
    elif file_type in ('jpg', 'jpeg'):
        b64_data = image_to_base64(file_bytes)
        mime_type = 'image/jpeg'
    elif file_type == 'png':
        b64_data = image_to_base64(file_bytes)
        mime_type = 'image/png'
    else:
        raise ValueError(f"Unsupported file type: {file_type}")

    image_part = {
        "mime_type": mime_type,
        "data": base64.b64decode(b64_data)
    }

    # === Stronger Prompt for Strict JSON ===
    extraction_prompt = """You are a medical AI assistant. Extract parameters from the medical report image.

Return **ONLY** valid JSON. No explanation, no markdown, no extra text.

{
  "extracted_params": {
    "age": <integer or null>,
    "weight": <float or null>,
    "gender": <0 or 1 or null>,
    "disease": <"Diabetes" or "Hypertension" or "Infection" or "Pain" or "Heart Disease" or null>,
    "blood_pressure": <integer or null>,
    "glucose": <integer or null>,
    "kidney_function": <float or null>,
    "liver_function": <float or null>,
    "allergy_flag": <0 or 1 or null>
  },
  "raw_findings": "2-3 sentence summary",
  "confidence_notes": "any assumptions or notes",
  "missing_params": ["list of missing parameters"],
  "patient_name": "name or Not mentioned",
  "report_date": "date or Not mentioned",
  "doctor_name": "name or Not mentioned"
}

Strict Rules:
- Return ONLY the JSON object.
- Use null if value not found.
- Do not add any text before or after JSON."""

    model = genai.GenerativeModel('gemini-2.0-flash-lite')

    response = model.generate_content(
        [image_part, extraction_prompt],
        generation_config=genai.GenerationConfig(
            temperature=0.0,           # Low temperature for more consistent output
            max_output_tokens=1500,
            response_mime_type="application/json"
        )
    )

    raw_text = response.text.strip()

    # === Improved JSON Cleaning ===
    # Remove any markdown code blocks
    raw_text = re.sub(r'^```(?:json)?\s*', '', raw_text, flags=re.IGNORECASE)
    raw_text = re.sub(r'\s*```$', '', raw_text, flags=re.IGNORECASE)
    raw_text = raw_text.strip()

    # Try to extract JSON object
    try:
        result = json.loads(raw_text)
    except json.JSONDecodeError:
        # Stronger fallback: Find first { ... } block
        match = re.search(r'(\{.*\})', raw_text, re.DOTALL)
        if match:
            try:
                result = json.loads(match.group(1))
            except:
                raise ValueError(f"Gemini ne valid JSON nahi diya. Raw: {raw_text[:300]}")
        else:
            raise ValueError(f"Gemini ne valid JSON nahi diya. Raw: {raw_text[:300]}")

    # Validation
    params = result.get('extracted_params', {})
    for field, (lo, hi) in PARAM_RANGES.items():
        val = params.get(field)
        if val is not None:
            try:
                params[field] = max(lo, min(hi, float(val)))
                if field in ('age', 'blood_pressure', 'glucose'):
                    params[field] = int(params[field])
            except:
                params[field] = None

    if params.get('disease') not in DISEASES:
        params['disease'] = None

    result['extracted_params'] = params
    result['missing_params'] = result.get('missing_params', [])

    return result