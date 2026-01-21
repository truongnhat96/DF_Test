# 🚀 QUICK START GUIDE - THỰC NGHIỆM G2DMNet

> **Hướng dẫn nhanh** để bắt đầu thực nghiệm với mô hình

---

## 📁 CÁC FILE MỚI ĐÃ TẠO

### 1. Tài liệu
- ✅ **ARCHITECTURE_DOCUMENTATION.md** - Tài liệu kiến trúc chi tiết
- ✅ **EXPERIMENT_GUIDE.md** - Hướng dẫn thực nghiệm đầy đủ
- ✅ **QUICK_START.md** - File này

### 2. Scripts thực nghiệm
- ✅ **experiments/run_ablation.py** - Tự động chạy ablation study
- ✅ **models/baseline_models.py** - Các mô hình baseline để so sánh
- ✅ **tools/visualize.py** - Công cụ visualization

---

## 🎯 THỰC NGHIỆM NHANH - 3 BƯỚC

### Bước 1️⃣: Test Model Hiện tại (Full)

```bash
# Chạy training với config mặc định (tất cả modules BẬT)
python train.py

# Sau khi training xong, test
python test.py
```

**Kết quả**: Model với GSFTM + CSMIAM + DECAM (Full configuration)

---

### Bước 2️⃣: Tắt GSFTM để So sánh

**File cần sửa**: `utils/config.py`

```python
# Mở file utils/config.py
# Tìm dòng 44 (hoặc search "use_gsftm")
# Sửa từ:
'use_gsftm': True,

# Thành:
'use_gsftm': False,  # ← TẮT GSFTM
```

Sau đó chạy lại:

```bash
python train.py
python test.py
```

**So sánh**: Xem file `evaluation_results/*.json` để so sánh AUC

---

### Bước 3️⃣: Visualize Attention Maps

```bash
# Cần cung cấp:
# - Đường dẫn ảnh test
# - Đường dẫn model checkpoint

python tools/visualize.py \
    --image "path/to/test_image.jpg" \
    --model "model/Deepfakes/best_Deepfakes_gsftmTrue_csmiamTrue_decamTrue.pth" \
    --mode all \
    --output "visualizations"
```

**Kết quả**: 
- Feature maps từ GSFTM, CSMIAM, EfficientNet
- DECAM attention heatmap
- Prediction confidence

---

## 🧪 ABLATION STUDY TỰ ĐỘNG

### Chạy tất cả 8 experiments

```bash
python experiments/run_ablation.py
```

**Script này sẽ tự động**:
1. Chạy 8 configurations khác nhau
2. Lưu kết quả vào `experiments/results/`
3. Tạo bảng so sánh AUC

**Cảnh báo**: Mất khoảng **8-10 giờ** (với mỗi experiment ~1 giờ)

---

## 📊 SO SÁNH VỚI BASELINE MODELS

### Bước 1: Test baseline models

**File tạo mới**: `test_baseline.py`

```python
import torch
from models.baseline_models import ResNet50Baseline, EfficientNetB0Baseline
from test import evaluate_multiple_datasets

# Load baseline model
model = ResNet50Baseline(num_classes=2)

# Train model (sửa train.py để dùng baseline)
# Hoặc chỉ test với pretrained weights

# Test
test_datasets = [
    "F:/STAR/dataSet/DataSets_image/Deepfakes",
    "F:/STAR/dataSet/DataSets_image/Face2Face",
]

# Evaluate (cần adapt code một chút)
```

### Bước 2: So sánh kết quả

Tạo bảng so sánh:

| Model | Params | Deepfakes AUC | Face2Face AUC | Training Time |
|-------|--------|---------------|----------------|---------------|
| ResNet-50 | 25.5M | XX.XX% | XX.XX% | Xh XXm |
| EfficientNet-B0 | 5.3M | XX.XX% | XX.XX% | Xh XXm |
| **G2DMNet (Full)** | 4.1M | **XX.XX%** | **XX.XX%** | Xh XXm |

---

## 🎨 VISUALIZATION EXAMPLES

### Ví dụ 1: Xem Feature Maps

```bash
python tools/visualize.py \
    --image "test_images/real_face.jpg" \
    --model "model/best_model.pth" \
    --mode features
```

Output:
- `visualizations/feature_maps/gsftm_features.png`
- `visualizations/feature_maps/csmiam_features.png`
- `visualizations/feature_maps/efficientnet_features.png`

---

### Ví dụ 2: Xem DECAM Attention

```bash
python tools/visualize.py \
    --image "test_images/fake_face.jpg" \
    --model "model/best_model.pth" \
    --mode decam
```

Output:
- `visualizations/decam/decam_attention.png` (heatmap overlay)

---

### Ví dụ 3: So sánh nhiều models

**Tạo script mới**: `compare_predictions.py`

```python
import torch
from tools.visualize import compare_models
from network.G2DMNet import G2DMNet
from models.baseline_models import ResNet50Baseline

# Load models
full_model = G2DMNet(use_gsftm=True, use_csmiam=True, use_decam=True)
full_model.load_state_dict(torch.load('model/full_model.pth'))

no_gsftm = G2DMNet(use_gsftm=False, use_csmiam=True, use_decam=True)
no_gsftm.load_state_dict(torch.load('model/no_gsftm_model.pth'))

baseline = ResNet50Baseline()
baseline.load_state_dict(torch.load('model/resnet50_baseline.pth'))

# Compare
models_dict = {
    'G2DMNet Full': full_model,
    'G2DMNet No GSFTM': no_gsftm,
    'ResNet-50': baseline,
}

compare_models(models_dict, 'test_images/suspicious.jpg')
```

---

## 📝 FILE ĐIỀU CHỈNH CHO CÁC THỰC NGHIỆM

### 1. Tắt/Bật Modules

**File**: `utils/config.py` (dòng 44-46)

```python
'use_gsftm': True/False,   # Gabor module
'use_csmiam': True/False,  # Attention module
'use_decam': True/False,   # Uncertainty module
```

---

### 2. Thay đổi Learning Rate

**File**: `utils/config.py` (dòng 53-54)

```python
'pretrain_lr': 1.5e-4,  # Thử: [1e-4, 1.5e-4, 2e-4]
'train_lr': 8e-6,       # Thử: [5e-6, 8e-6, 1e-5]
```

---

### 3. Thay đổi Batch Size

**File**: `utils/config.py` (dòng 51)

```python
'batch_size': 16,  # Thử: [8, 16, 32] (tùy GPU)
```

---

### 4. Thay đổi Gabor Parameters

**File**: `network/GSFTM.py` (dòng 11-17)

```python
num_scales=5,          # Thử: [3, 5, 7]
num_orientations=8,    # Thử: [4, 8, 12]
high_freq_weight=0.8,  # Thử: [0.6, 0.8, 1.0]
```

---

### 5. Thay đổi DECAM Threshold

**File**: `train.py` (dòng 317)

```python
T_f, T_p = calculate_tf_tp(
    percentile=90,  # Thử: [80, 85, 90, 95]
)
```

---

## 🔍 PHÂN TÍCH KẾT QUẢ

### Xem TensorBoard Logs

```bash
tensorboard --logdir=logs/
```

Truy cập: http://localhost:6006

**Metrics quan trọng**:
- **AUC/val**: Chỉ số chính (càng cao càng tốt)
- **Loss/total**: Giảm đều → học tốt
- **Accuracy/train vs val**: Gap lớn → overfitting

---

### Xem Confusion Matrix

File: `picture/*_confusion_matrix.png`

```
              Predicted
              Real  Fake
Actual Real   TP    FP   ← FP cao: Model hay báo Real thành Fake
       Fake   FN    TN   ← FN cao: Model bỏ sót Fake
```

**Điều chỉnh**:
- FP cao → Tăng `pretrain_real_ratio` (cho model thấy nhiều Real hơn)
- FN cao → Tăng `hard_sample_ratio` (cho model học Fake khó hơn)

---

### Đọc Evaluation Results

File: `evaluation_results/*.json`

```json
[
  {
    "dataset": "Deepfakes",
    "accuracy": 0.9234,
    "auc": 0.9567,
    "recall": 0.9012,
    "f1": 0.9123
  },
  ...
]
```

**Chỉ số quan trọng**:
- **AUC**: Tổng thể performance (threshold-independent)
- **Recall**: Khả năng bắt được Fake (quan trọng cho security)
- **F1**: Cân bằng Precision và Recall

---

## ⚠️ TROUBLESHOOTING

### Lỗi 1: Out of Memory (OOM)

```
RuntimeError: CUDA out of memory
```

**Giải pháp**:
```python
# Sửa utils/config.py
'batch_size': 8,  # Giảm từ 16 xuống 8
```

---

### Lỗi 2: FFT Error với float16

```
RuntimeError: "fft_cuda" not implemented for 'Half'
```

**Đã fix** trong `network/DECAM.py` (dòng 53-60) - tự động convert sang float32

---

### Lỗi 3: Model checkpoint không load được

```
KeyError: 'scale_conv.0.weight'
```

**Nguyên nhân**: Model architecture khác với checkpoint

**Giải pháp**: Đảm bảo config modules giống khi train

---

## 📚 HỌC THÊM

### 1. Đọc tài liệu chi tiết
- [ARCHITECTURE_DOCUMENTATION.md](ARCHITECTURE_DOCUMENTATION.md) - Hiểu kiến trúc sâu
- [EXPERIMENT_GUIDE.md](EXPERIMENT_GUIDE.md) - Hướng dẫn thực nghiệm đầy đủ

### 2. Xem code gốc
- `network/G2DMNet.py` - Main model
- `network/GSFTM.py` - Gabor module
- `network/CSMIAM.py` - Attention module
- `network/DECAM.py` - Uncertainty module

### 3. Papers liên quan
- FaceForensics++: https://arxiv.org/abs/1901.08971
- CBAM Attention: https://arxiv.org/abs/1807.06521
- EfficientNet: https://arxiv.org/abs/1905.11946

---

## ✅ CHECKLIST THỰC NGHIỆM CƠ BẢN

- [ ] Chạy Full model (baseline)
- [ ] Tắt GSFTM → so sánh AUC
- [ ] Tắt CSMIAM → so sánh AUC
- [ ] Tắt DECAM → so sánh AUC
- [ ] Visualize feature maps
- [ ] Visualize DECAM attention
- [ ] So sánh với ResNet-50 baseline
- [ ] Thử nghiệm learning rate khác
- [ ] Cross-dataset evaluation

---

## 🎯 MỤC TIÊU HỌC TẬP

### Tuần 1: Hiểu cơ bản
- ✅ Đọc ARCHITECTURE_DOCUMENTATION.md
- ✅ Chạy training/testing thành công
- ✅ Hiểu flow của code

### Tuần 2: Thực nghiệm
- ✅ Ablation study (tắt từng module)
- ✅ Visualize features và attention
- ✅ Thử thay đổi hyperparameters

### Tuần 3: Nâng cao
- ✅ Implement baseline models
- ✅ Cross-dataset evaluation
- ✅ Viết paper/báo cáo kết quả

---

**Chúc bạn thành công!** 🚀

*Có thắc mắc? Hỏi tôi bất cứ lúc nào!*
