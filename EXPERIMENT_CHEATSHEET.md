# 📌 TÓM TẮT FILE ĐỂ THỰC NGHIỆM

> **Cheat sheet** nhanh - Các file quan trọng để thao tác model

---

## 🎯 FILE CHÍNH ĐỂ THAY ĐỔI CẤU HÌNH

### 1️⃣ **Bật/Tắt Modules** → `utils/config.py`

**Dòng 44-46**: Điều khiển modules

```python
'use_gsftm': True,    # ← Đổi True/False để bật/tắt Gabor
'use_csmiam': True,   # ← Đổi True/False để bật/tắt Attention  
'use_decam': True,    # ← Đổi True/False để bật/tắt Uncertainty
```

**Các cấu hình phổ biến**:

| Cấu hình | GSFTM | CSMIAM | DECAM | Mục đích |
|----------|-------|--------|-------|----------|
| Baseline | ❌ | ❌ | ❌ | So sánh cơ bản |
| +Gabor | ✅ | ❌ | ❌ | Đo tác dụng Gabor |
| +Attention | ❌ | ✅ | ❌ | Đo tác dụng Attention |
| Full | ✅ | ✅ | ✅ | Tốt nhất |

---

### 2️⃣ **Thay đổi Hyperparameters** → `utils/config.py`

**Dòng 51**: Batch size
```python
'batch_size': 16,  # Thử: 8, 16, 32
```

**Dòng 53-54**: Learning rates
```python
'pretrain_lr': 1.5e-4,  # Thử: 1e-4, 1.5e-4, 2e-4
'train_lr': 8e-6,       # Thử: 5e-6, 8e-6, 1e-5
```

**Dòng 52**: Số epochs
```python
'pretrain_epochs': 10,  # Giai đoạn 1
'train_epochs': 20,     # Giai đoạn 3
```

**Dòng 35-36**: Data augmentation
```python
'pretrain_real_ratio': 0.7,   # Tỷ lệ Real:Fake = 7:3
'hard_sample_ratio': 0.3,     # 30% là hard samples
```

---

### 3️⃣ **Gabor Parameters** → `network/GSFTM.py`

**Dòng 14-17**: Constructor parameters

```python
num_scales=5,          # Số tỷ lệ Gabor (thử: 3, 5, 7)
num_orientations=8,    # Số hướng (thử: 4, 8, 12)
ksize=31,              # Kích thước kernel
high_freq_weight=0.8,  # Trọng số tần số cao (thử: 0.6, 0.8, 1.0)
```

**Ảnh hưởng**:
- Tăng scales/orientations → Chính xác hơn nhưng chậm hơn
- Tăng high_freq_weight → Nhạy với artifacts hơn

---

### 4️⃣ **DECAM Thresholds** → `train.py`

**Dòng 317**: Tính threshold

```python
T_f, T_p = calculate_tf_tp(
    model=model,
    train_dataset=train_dataset,
    sample_ratio=0.1,      # 10% data để tính threshold
    percentile=90,         # Thử: 80, 85, 90, 95
    focus_face_core=True   # Chỉ dùng vùng trung tâm
)
```

**Ảnh hưởng**:
- Percentile thấp (80) → Attention nhiều vùng hơn
- Percentile cao (95) → Chỉ attention vùng "rất bất thường"

---

## 🧪 SCRIPTS THỰC NGHIỆM

### Script 1: Ablation Study Tự động

**File**: `experiments/run_ablation.py`

```bash
python experiments/run_ablation.py
```

**Chức năng**: Tự động chạy 8 configurations và lưu kết quả

---

### Script 2: Baseline Models

**File**: `models/baseline_models.py`

```python
from models.baseline_models import ResNet50Baseline, EfficientNetB0Baseline

# Tạo model
model = ResNet50Baseline(num_classes=2)

# Dùng trong train.py (thay G2DMNet)
```

**Có sẵn**:
- ResNet50Baseline
- EfficientNetB0Baseline  
- MobileNetV3Baseline
- XceptionBaseline (cần `pip install timm`)

---

### Script 3: Visualization

**File**: `tools/visualize.py`

```bash
# Xem feature maps
python tools/visualize.py \
    --image "test.jpg" \
    --model "model/best.pth" \
    --mode features

# Xem DECAM attention
python tools/visualize.py \
    --image "test.jpg" \
    --model "model/best.pth" \
    --mode decam

# Xem tất cả
python tools/visualize.py \
    --image "test.jpg" \
    --model "model/best.pth" \
    --mode all
```

---

## 📊 FILE KẾT QUẢ

### Đọc TensorBoard logs

```bash
tensorboard --logdir=logs/
```

**Metrics quan trọng**:
- `AUC/val` - Chỉ số chính
- `Loss/total` - Giảm đều là tốt
- `Accuracy/train` vs `Accuracy/val` - Gap lớn = overfitting

---

### Evaluation Results

**File**: `evaluation_results/*.json`

```json
[
  {
    "dataset": "Deepfakes",
    "accuracy": 0.92,
    "auc": 0.95,
    "recall": 0.90,
    "f1": 0.91
  }
]
```

---

### Confusion Matrix

**File**: `picture/*_confusion_matrix.png`

```
              Predicted
              Real  Fake
Actual Real   TP    FP   ← False Positive
       Fake   FN    TN   ← False Negative
```

---

## 🔧 THAY ĐỔI NHANH - BẢNG TÓM TẮT

| Muốn thay đổi | File | Dòng | Giá trị |
|---------------|------|------|---------|
| Tắt GSFTM | `utils/config.py` | 44 | `False` |
| Tắt CSMIAM | `utils/config.py` | 45 | `False` |
| Tắt DECAM | `utils/config.py` | 46 | `False` |
| Giảm batch size | `utils/config.py` | 51 | `8` |
| Tăng learning rate | `utils/config.py` | 53-54 | `2e-4`, `1e-5` |
| Ít Gabor filters | `network/GSFTM.py` | 14-15 | `3`, `4` |
| DECAM threshold | `train.py` | 317 | `percentile=85` |

---

## ⚡ QUICK COMMANDS

### Train model
```bash
python train.py
```

### Test model  
```bash
python test.py
```

### Ablation study
```bash
python experiments/run_ablation.py
```

### Visualize
```bash
python tools/visualize.py --image IMG --model MODEL
```

### View logs
```bash
tensorboard --logdir=logs/
```

---

## 🎯 WORKFLOW THỰC NGHIỆM

```
1. Sửa config.py → Bật/tắt modules
2. Chạy train.py → Huấn luyện
3. Chạy test.py → Đánh giá
4. Xem results/ → So sánh AUC
5. Lặp lại với config khác
```

---

**File này để in ra hoặc mở bên cạnh khi code!** 📄
