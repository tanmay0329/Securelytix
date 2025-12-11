import cv2
import pytesseract
import numpy as np
from PIL import Image
import re
import spacy
import pandas as pd

nlp = spacy.load("en_core_web_sm")


def preprocess_image(path):
    img = cv2.imread(path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.fastNlMeansDenoising(gray, h=30)

    thresh = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        35, 11
    )

    coords = np.column_stack(np.where(thresh < 255))
    angle = cv2.minAreaRect(coords)[-1]

    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    (h, w) = thresh.shape
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    corrected = cv2.warpAffine(thresh, M, (w, h),
                               flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return img, corrected

def extract_text(processed_img):
    config = r'--oem 3 --psm 6'
    return pytesseract.image_to_string(processed_img, config=config)


def clean_text(t):
    t = re.sub(r'\s+', ' ', t)
    t = re.sub(r'[^\x20-\x7E]', '', t)
    return t.strip()

def extract_pii(text):
    doc = nlp(text)
    pii = {
        "PERSON": [],
        "GPE": [],
        "ORG": [],
        "DATE": [],
        "PHONE": [],
        "ID": [],
    }

    for ent in doc.ents:
        if ent.label_ in pii:
            pii[ent.label_].append(ent.text)

    phone_matches = re.findall(r'\b[0-9]{10}\b', text)
    date_matches = re.findall(r'\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b', text)
    id_matches = re.findall(r'\b[A-Za-z0-9]{6,12}\b', text)

    pii["PHONE"].extend(phone_matches)
    pii["DATE"].extend(date_matches)
    pii["ID"].extend(id_matches)

    return pii

def redact_image(original_img, text):
    data = pytesseract.image_to_data(original_img, output_type=pytesseract.Output.DICT)

    patterns = [
        r'\b[0-9]{10}\b',
        r'\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b',
        r'\b[A-Za-z0-9]{6,12}\b'
    ]

    for i, word in enumerate(data['text']):
        if any(re.search(p, word) for p in patterns):
            x, y, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
            cv2.rectangle(original_img, (x, y), (x + w, y + h), (0, 0, 0), -1)

    return original_img

paths = [
    "page_14.jpg",
    "page_30.jpg",
    "page_35.jpg"
]

excel_rows = []

for p in paths:
    print("\n====================================")
    print("Processing:", p)

    orig, processed = preprocess_image(p)
    text = extract_text(processed)
    cleaned = clean_text(text)

    print("\nExtracted Text (Preview):\n", cleaned[:500], "...")

    pii = extract_pii(cleaned)
    print("\nPII Found:", pii)

    redacted = redact_image(orig.copy(), cleaned)
    out_path = p.replace(".jpg", "_redacted.jpg")
    cv2.imwrite(out_path, redacted)
    print("Redacted image saved:", out_path)

    excel_rows.append({
        "Image": p,
        "Extracted_Text": cleaned,
        "PERSON": ", ".join(pii["PERSON"]),
        "DATE": ", ".join(pii["DATE"]),
        "PHONE": ", ".join(pii["PHONE"]),
        "ID": ", ".join(pii["ID"]),
        "GPE": ", ".join(pii["GPE"]),
        "ORG": ", ".join(pii["ORG"]),
    })

df = pd.DataFrame(excel_rows)
df.to_excel("results.xlsx", index=False)

print("\n\n==============================")
print("EXCEL FILE GENERATED: results.xlsx")
print("==============================")
