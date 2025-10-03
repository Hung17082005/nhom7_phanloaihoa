import os, json, sys, time, numpy as np
from PIL import Image
from tqdm import tqdm
import torch, torch.nn as nn
from torchvision import models, transforms

# ================== CẤU HÌNH NHANH ==================
ROOT = r"C:\Users\PHI HUNG\Downloads\archive\flower_data"  # đổi nếu cần
SUBSETS = ["train", "valid", "test"]                       # có thể thử ["train"] trước
BATCH_SIZE = 64                                            # tăng/giảm tuỳ RAM/CPU
SAVE_EVERY = 500                                           # lưu checkpoint mỗi N ảnh
RESUME = True                                              # bật resume nếu đã có file cũ
QUICK_MAX = None                                           # ví dụ 1500 để build nhanh trước; None = build full

# ================== ĐƯỜNG DẪN LƯU ====================
APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEI_DIR = os.path.join(APP_DIR, "weights")
os.makedirs(WEI_DIR, exist_ok=True)

EMB_PATH = os.path.join(WEI_DIR, "index_embeddings.npy")
LAB_PATH = os.path.join(WEI_DIR, "index_labels.npy")
PTH_PATH = os.path.join(WEI_DIR, "index_paths.json")

# ================== MAP NHÃN ==========================
cat_to_name = {}
map_path = os.path.join(ROOT, "cat_to_name.json")
if os.path.exists(map_path):
    with open(map_path, "r", encoding="utf-8") as f:
        cat_to_name = json.load(f)

# ================== TIỀN XỬ LÝ & MODEL =================
tfm = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])

print("🔧 Khởi tạo MobileNetV2…", flush=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
try:
    net = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V2)
except Exception as e:
    print("⚠️ Không tải được weights ImageNet, dùng weights=None:", e, flush=True)
    net = models.mobilenet_v2(weights=None)
net.classifier = nn.Identity()
net.eval().to(device)
print("✅ MobileNetV2 sẵn sàng (CUDA:", torch.cuda.is_available(), ")", flush=True)

# ================== THU THẬP ẢNH ======================
def collect_items():
    items = []
    if not os.path.isdir(ROOT):
        print(f"❌ Không thấy ROOT: {ROOT}", flush=True)
        return items
    for subset in SUBSETS:
        subset_dir = os.path.join(ROOT, subset)
        if not os.path.isdir(subset_dir):
            print(f"⚠️ Bỏ qua {subset} (không có).", flush=True)
            continue
        for cls in sorted(os.listdir(subset_dir)):
            cls_dir = os.path.join(subset_dir, cls)
            if not os.path.isdir(cls_dir):
                continue
            label = cat_to_name.get(cls, cls)
            for fname in os.listdir(cls_dir):
                if fname.lower().endswith((".jpg",".jpeg",".png",".webp")):
                    abs_path = os.path.join(cls_dir, fname)
                    rel_path = os.path.join(subset, cls, fname).replace("\\","/")
                    items.append((abs_path, rel_path, label))
    return items

items = collect_items()
if not items:
    print("⚠️ Không có ảnh hợp lệ.", flush=True); sys.exit(0)

# Nếu QUICK_MAX được đặt, chỉ lấy bấy nhiêu ảnh đầu để build nhanh
if QUICK_MAX is not None and QUICK_MAX > 0:
    items = items[:QUICK_MAX]
print(f"🖼️ Số ảnh cần xử lý: {len(items)} (QUICK_MAX={QUICK_MAX})", flush=True)

# ================== RESUME / CHECKPOINT ================
embs, labels, paths = [], [], []
done_set = set()

if RESUME and os.path.exists(EMB_PATH) and os.path.exists(LAB_PATH) and os.path.exists(PTH_PATH):
    try:
        # nạp trước dữ liệu đã có
        embs = np.load(EMB_PATH).tolist()
        labels = np.load(LAB_PATH).tolist()
        with open(PTH_PATH, "r", encoding="utf-8") as f:
            paths = json.load(f)
        done_set = set(paths)
        print(f"♻️ Resume: đã có {len(paths)} ảnh, sẽ bỏ qua ảnh đã xử lý.", flush=True)
    except Exception as e:
        print("⚠️ Resume thất bại, xử lý lại từ đầu:", e, flush=True)
        embs, labels, paths, done_set = [], [], [], set()

# Lọc bỏ ảnh đã làm
if done_set:
    items = [(a,r,l) for (a,r,l) in items if r not in done_set]
    print(f"🔎 Còn lại cần làm: {len(items)} ảnh.", flush=True)

# ================== CHẠY THEO BATCH ====================
def save_checkpoint():
    np.save(EMB_PATH, np.array(embs, dtype="float32"))
    np.save(LAB_PATH, np.array(labels, dtype=object))
    json.dump(paths, open(PTH_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

last_save = time.time()
with torch.no_grad():
    for i in tqdm(range(0, len(items), BATCH_SIZE), desc="🔍 Trích embedding (MobileNetV2)"):
        batch = items[i:i+BATCH_SIZE]
        imgs, b_labels, b_paths = [], [], []
        for abs_path, rel_path, label in batch:
            try:
                # Nếu file đang ở OneDrive dạng “chỉ online”, mở lần đầu sẽ tải → chậm
                img = Image.open(abs_path).convert("RGB")
                imgs.append(tfm(img))
                b_labels.append(label)
                b_paths.append(rel_path)
            except Exception as e:
                print("Skip:", abs_path, e, flush=True)
        if not imgs:
            continue
        X = torch.stack(imgs).to(device)
        feats = net(X).cpu().numpy().astype("float32")
        embs.extend(feats)
        labels.extend(b_labels)
        paths.extend(b_paths)

        # lưu định kỳ tránh mất công
        if (i+BATCH_SIZE) % SAVE_EVERY == 0 or (time.time() - last_save) > 60:
            save_checkpoint()
            last_save = time.time()


# Lưu cuối
embeddings = np.vstack(embs)
np.save(EMB_PATH, embeddings)
np.save(LAB_PATH, np.array(labels, dtype=object))
json.dump(paths, open(PTH_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

print(f"\n✅ Hoàn tất! Đã tạo {len(paths)} embedding.")
print("📂 Đã lưu file index vào:")
print("   -", os.path.abspath(EMB_PATH))
print("   -", os.path.abspath(LAB_PATH))
print("   -", os.path.abspath(PTH_PATH))