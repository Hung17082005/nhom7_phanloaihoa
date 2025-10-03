import os, json, sqlite3, numpy as np
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, send_from_directory
from werkzeug.utils import secure_filename
from PIL import Image

import torch
import torch.nn as nn
from torchvision import models, transforms

from sklearn.metrics.pairwise import cosine_similarity
from joblib import load

# ================== PATHS ==================
APP_DIR = os.path.dirname(os.path.abspath(__file__))
WEI_DIR  = os.path.join(APP_DIR, "weights")
WEB_DIR  = os.path.join(APP_DIR, "app_web")
UP_DIR   = os.path.join(APP_DIR, "uploads")
DB_PATH  = os.path.join(APP_DIR, "history.db")

os.makedirs(WEI_DIR, exist_ok=True)
os.makedirs(UP_DIR, exist_ok=True)

# >>> DATASET ROOT của bạn
DATASET_ROOT = r"C:\Users\PHI HUNG\Downloads\archive\flower_data"

# ================== FLASK ==================
app = Flask(__name__, template_folder=os.path.join(WEB_DIR, "templates"),
                     static_folder=os.path.join(WEB_DIR, "static"))

@app.route("/uploads/<path:filename>")
def serve_upload(filename):
    return send_from_directory(UP_DIR, filename)

@app.route("/dataset/<path:filename>")
def serve_dataset(filename):
    return send_from_directory(DATASET_ROOT, filename)

# ================== FEATURE EXTRACTOR (MobileNetV2) ==================
infer_tf = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_backbone = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V2)
_backbone.classifier = nn.Identity()
_backbone.eval().to(device)

@torch.no_grad()
def extract_embedding(pil_img: Image.Image) -> np.ndarray:
    x = infer_tf(pil_img).unsqueeze(0).to(device)
    return _backbone(x).cpu().numpy().astype("float32")[0]  # (1280,)

def _safe_load(path, loader):
    try:
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            return None
        return loader(path)
    except Exception:
        return None

# ================== LOAD INDEX & TRAITS ==================
emb_p = os.path.join(WEI_DIR, "index_embeddings.npy")
lab_p = os.path.join(WEI_DIR, "index_labels.npy")
pth_p = os.path.join(WEI_DIR, "index_paths.json")

INDEX_EMB = _safe_load(emb_p, np.load)  # (N,1280)
INDEX_LAB = _safe_load(lab_p, lambda p: np.load(p, allow_pickle=True))
INDEX_PTH = _safe_load(pth_p, lambda p: json.load(open(p, "r", encoding="utf-8")))

if INDEX_EMB is None or INDEX_LAB is None or INDEX_PTH is None:
    print("⚠️ Chưa thấy index trong 'weights/'. Chạy scripts/build_index.py trước.")
else:
    print(f"✅ Index loaded: {len(INDEX_LAB)} images.")

if isinstance(INDEX_LAB, np.ndarray) and INDEX_LAB.dtype == object:
    try:
        INDEX_LAB = INDEX_LAB.astype(str)
    except:
        pass

CLASS_NAMES = sorted(list(set(INDEX_LAB.tolist()))) if INDEX_LAB is not None else []

# Mô tả loài hoa
TRAIT_FILE = os.path.join(WEI_DIR, "flower_traits.json")
FLOWER_TRAITS = {}
if os.path.exists(TRAIT_FILE):
    try:
        with open(TRAIT_FILE, "r", encoding="utf-8") as f:
            FLOWER_TRAITS = json.load(f)
    except Exception as e:
        print("⚠️ Không đọc được flower_traits.json:", e)

# ================== CLASSIFIERS (tuỳ chọn) ==================
def L(name): return os.path.join(WEI_DIR, name)
CLS_MODELS = {
    "knn":    _safe_load(L("cls_knn.joblib"), load),
    "rf":     _safe_load(L("cls_rf.joblib"), load),
    "svm":    _safe_load(L("cls_svm.joblib"), load),
    "logreg": _safe_load(L("cls_logreg.joblib"), load),
    "dtree":  _safe_load(L("cls_dtree.joblib"), load),
    "nb":     _safe_load(L("cls_nb.joblib"), load),
}
ALGO_LABELS = {
    "knn": "KNN (embedding)",
    "rf": "Random Forest",
    "svm": "SVM (RBF)",
    "logreg": "Logistic Regression",
    "dtree": "Decision Tree",
    "nb": "Naive Bayes",
}

# ================== HISTORY (SQLite) ==================
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""CREATE TABLE IF NOT EXISTS history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT,
                    top_label TEXT,
                    probability REAL,
                    created_at TEXT
                 )""")
    conn.commit(); conn.close()

def save_history(filename, top_label, prob):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("INSERT INTO history (filename, top_label, probability, created_at) VALUES (?,?,?,?)",
              (filename, top_label, float(prob), datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    conn.commit(); conn.close()

def load_history(limit=50):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT filename, top_label, probability, created_at FROM history ORDER BY id DESC LIMIT ?", (limit,))
    rows = c.fetchall()
    conn.close()
    return rows

init_db()

# ================== HELPERS ==================
def topk_similar(query_emb: np.ndarray, k: int = 8):
    """Trả về danh sách ảnh tương tự (độ tương đồng cosine)."""
    if INDEX_EMB is None: 
        return []
    sims = cosine_similarity(query_emb.reshape(1, -1), INDEX_EMB)[0]
    idx = np.argsort(-sims)[:k]
    return [{"path": INDEX_PTH[i], "label": str(INDEX_LAB[i]), "score": float(sims[i])} for i in idx]

def predict_with_algo(emb: np.ndarray, algo="knn"):
    """Top-5 xác suất lớp (đã sort giảm dần). Nếu không có model -> suy từ retrieval."""
    model = CLS_MODELS.get(algo)
    if model is not None and hasattr(model, "predict_proba"):
        probs = model.predict_proba([emb])[0]
        classes = model.classes_.astype(str)
        out = list(zip(classes.tolist(), probs.tolist()))
        out = sorted(out, key=lambda x: -x[1])[:5]     # sort & lấy top-5
        return out

    # fallback: dùng retrieval để suy xác suất tương đối
    sims = topk_similar(emb, k=5)
    if not sims: 
        return []
    total = sum(max(s["score"], 0) for s in sims)
    if total <= 0:
        return [(sims[0]["label"], 1.0)]
    out = [(s["label"], s["score"]/total) for s in sims]
    out = sorted(out, key=lambda x: -x[1])[:5]         # sort & lấy top-5
    return out

# ================== ROUTES ==================
@app.route("/", methods=["GET"])
def index():
    has_index = INDEX_EMB is not None
    return render_template("index.html",
                           algo_labels=ALGO_LABELS,
                           class_names=CLASS_NAMES,
                           has_index=has_index)

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files.get("image")
    if not file or file.filename == "": 
        return redirect(url_for("index"))
    algo = request.form.get("algo", "knn")
    ksim = int(request.form.get("ksim", 10))

    fname = datetime.now().strftime("%Y%m%d_%H%M%S_") + secure_filename(file.filename)
    save_path = os.path.join(UP_DIR, fname)
    file.save(save_path)

    img = Image.open(save_path).convert("RGB")
    emb = extract_embedding(img)

    # Top-5 đã sort
    cls_probs = predict_with_algo(emb, algo=algo)
    cls_probs = sorted(cls_probs, key=lambda x: -x[1])[:5]

    # Ảnh tương tự (cosine)
    similar_raw = topk_similar(emb, k=ksim)
    # gắn mô tả vào từng ảnh tương tự
    similar = []
    for s in similar_raw:
        similar.append({
            "path": s["path"],
            "label": s["label"],
            "score": s["score"],                          # cosine similarity (-1..1)
            "desc": FLOWER_TRAITS.get(s["label"], "Chưa có mô tả cho loài hoa này.")
        })

    best_label, best_prob = (cls_probs[0] if cls_probs else ("unknown", 0.0))
    save_history(fname, best_label, best_prob)

    flower_info = FLOWER_TRAITS.get(best_label, "Chưa có thông tin về loài hoa này.")

    return render_template(
        "result.html",
        uploaded_url=url_for("serve_upload", filename=fname),
        algo=algo,
        algo_name=ALGO_LABELS.get(algo, algo),
        predictions=cls_probs,
        similar=similar,
        flower_info=flower_info
    )

@app.route("/history")
def history():
    rows = load_history()
    return render_template("history.html", rows=rows)

@app.route("/search", methods=["GET","POST"])
def search():
    results, query = [], ""
    if request.method == "POST":
        query = request.form.get("query", "").strip().lower()
        if query:
            results = [p for (p, l) in zip(INDEX_PTH, INDEX_LAB) if query in str(l).lower()]
    return render_template("search.html", results=results, query=query)

if __name__ == "__main__":
    app.run(debug=True)
