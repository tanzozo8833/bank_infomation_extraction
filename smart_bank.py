import os
import cv2
import json
import numpy as np
import re
import torch
from paddleocr import PaddleOCR
from sklearn.cluster import DBSCAN
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

def is_bank_text(text: str) -> bool:
    return "bank" in text.lower()

def is_account_text(text: str) -> bool:
    # Chỉ cho phép số + khoảng trắng
    return bool(re.fullmatch(r"[0-9 ]+", text.strip()))

# ===============================
# 1. AUTO DETECT DEVICE
# ===============================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"✅ Running on device: {DEVICE}")

# ===============================
# 2. INIT MODELS
# ===============================
ocr = PaddleOCR(lang="vi", use_angle_cls=False, use_gpu=(DEVICE=="cuda"))

embedder = SentenceTransformer(
    "paraphrase-multilingual-MiniLM-L12-v2",
    device=DEVICE
)

LABELS = {
    "recipient_bank": "BANK, bank (bank)",
    "recipient_account": "123456789012",
    "amount": "VND 123,456,789d vnd",
    "datetime": "10:30 12 thg 5, 2025, 10:30 25/10/2025, 10:30 - 25-10-2025"
}

label_vecs = {k: embedder.encode(v) for k, v in LABELS.items()}

# ===============================
# 3. OCR STEP
# ===============================
def run_ocr(image_path):
    img = cv2.imread(image_path)
    result = ocr.ocr(img, cls=False)

    items = []
    for line in result:
        for res in line:
            box = np.array(res[0]).astype(int)
            text = res[1][0]
            items.append({"text": text, "box": box})

    return items

# ===============================
# 4. SPATIAL CLUSTERING
# ===============================
def cluster_boxes(items):
    centers = []
    for it in items:
        b = it["box"]
        cx = b[:,0].mean()
        cy = b[:,1].mean()
        centers.append([cx, cy])

    X = np.array(centers)
    clustering = DBSCAN(eps=60, min_samples=1).fit(X)

    groups = {}
    for idx, label in enumerate(clustering.labels_):
        groups.setdefault(label, []).append(items[idx])

    return list(groups.values())

# ===============================
# 5. ZERO-SHOT CLASSIFICATION
# ===============================
def classify_region(text):
    text_vec = embedder.encode(text)
    scores = {
        label: float(cosine_similarity([text_vec], [vec])[0][0])
        for label, vec in label_vecs.items()
    }
    best = max(scores, key=scores.get)
    return best, scores

# ===============================
# 6. FIELD EXTRACTION
# ===============================
def extract_value(text, field):
    if field == "amount":
        m = re.search(r"([\d\.,]+)\s*(vnd|vnđ|đ)", text.lower())
        return m.group(1) if m else None

    if field == "recipient_account":
        m = re.search(r"\b\d{9,18}\b", text)
        return m.group(0) if m else None

    if field == "datetime":
        m = re.search(r"\d{1,2}\s*thg\s*\d{1,2}[^0-9]*\d{2}:\d{2}", text.lower())
        return m.group(0) if m else None

    if field == "recipient_bank":
        return text.strip()

    return None

def split_region_fine(grp):
    # mỗi line nhỏ sẽ trở thành 1 "micro region"
    fine_regions = []
    for item in grp:
        text = item["text"].strip()
        if len(text) > 3:
            fine_regions.append(text)
    return fine_regions
def is_valid_account(text: str) -> bool:
    t = text.strip()
    return bool(re.fullmatch(r"[0-9 ]+", t)) and len(t.replace(" ", "")) >= 6
# ===============================
# 7. MAIN PIPELINE
# ===============================
def process_image(image_path):
    print(f"\n📷 Processing: {image_path}")

    items = run_ocr(image_path)
    groups = cluster_boxes(items)

    # Tạo micro-regions (nhỏ hơn để bắt số tốt hơn)
    regions = []
    for g in groups:
        for item in g:
            text = item["text"].strip()
            if len(text) > 2:
                regions.append(text)

    final = {
        "recipient_bank": [],
        "recipient_account": [],
        "amount": None,
        "datetime": None
    }

    best_fallback = {
        "recipient_bank": ("", -1),
        "recipient_account": ("", -1),
        "amount": ("", -1),
        "datetime": ("", -1)
    }

    debug_regions = []

    for region_text in regions:
        label, scores = classify_region(region_text)
        confidence = scores[label]

        clean_text = region_text.strip()

        debug_regions.append({
            "region_text": clean_text,
            "predicted_label": label,
            "confidence": confidence
        })

        # ====== BANK ======
        if label == "recipient_bank":
            if "bank" in clean_text.lower():
                if len(final["recipient_bank"]) < 2:
                    final["recipient_bank"].append(clean_text)

        # ====== ACCOUNT (STRICT PATTERN) ======
        elif label == "recipient_account":
            if is_valid_account(clean_text):
                if len(final["recipient_account"]) < 2:
                    final["recipient_account"].append(clean_text)

        # ====== AMOUNT ======
        elif label == "amount":
            if confidence > best_fallback["amount"][1]:
                final["amount"] = clean_text
                best_fallback["amount"] = (clean_text, confidence)

        # ====== DATETIME ======
        elif label == "datetime":
            if confidence > best_fallback["datetime"][1]:
                final["datetime"] = clean_text
                best_fallback["datetime"] = (clean_text, confidence)

        # ====== GLOBAL FALLBACK STORAGE ======
        if confidence > best_fallback[label][1]:
            best_fallback[label] = (clean_text, confidence)

    # ====== FALLBACK STRICT ======

    if not final["recipient_bank"]:
        final["recipient_bank"].append(best_fallback["recipient_bank"][0])

    if not final["recipient_account"]:
        fb_text = best_fallback["recipient_account"][0]
        if is_valid_account(fb_text):
            final["recipient_account"].append(fb_text)

    if final["amount"] is None:
        final["amount"] = best_fallback["amount"][0]

    if final["datetime"] is None:
        final["datetime"] = best_fallback["datetime"][0]

    result = {
        "image": os.path.basename(image_path),
        "fields": final,
        "debug_regions": debug_regions
    }

    return result

# ===============================
# 8. RUN FOLDER
# ===============================
def process_folder(folder="img"):
    all_results = []
    for f in os.listdir(folder):
        if f.lower().endswith((".png", ".jpg", ".jpeg")):
            path = os.path.join(folder, f)
            res = process_image(path)
            all_results.append(res)

    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    print("\n✅ Done! Saved to result.json")

# ===============================
# 9. ENTRY
# ===============================
if __name__ == "__main__":
    process_folder("img")
