# 📐 TÀI LIỆU KIẾN TRÚC G2DMNet - DEEPFAKE DETECTION

> **Tài liệu kỹ thuật chi tiết** - Được tạo từ reverse engineering code  
> **Ngày tạo**: 10/01/2026  
> **Mục đích**: Hiểu sâu kiến trúc mô hình phát hiện Deepfake

---

## 🎯 TỔNG QUAN KIẾN TRÚC

### Thông tin cơ bản
- **Tên mô hình**: G2DMNet (Gabor Dual-Domain Multi-scale Network)
- **Nhiệm vụ**: Binary Classification (Real vs Fake faces)
- **Input**: RGB Image (224×224×3)
- **Output**: 2 classes (0=Real, 1=Fake)
- **Backbone**: EfficientNet-B0 (pretrained ImageNet)

### Kiến trúc tổng thể

```
┌──────────────────────────────────────────────────────────────────┐
│                         INPUT IMAGE                              │
│                      (Batch, 3, 224, 224)                        │
└──────────────────────────┬───────────────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────────────┐
│  MODULE 1: GSFTM (Gabor Spatial-Frequency Transformation)        │
│  ┌──────────────┐         ┌───────────────┐                      │
│  │ Spatial Path │         │ Frequency Path│                      │
│  │  (Gabor Conv)│         │  (FFT + Gabor)│                      │
│  └──────┬───────┘         └──────┬────────┘                      │
│         │                        │                               │
│         └────────┬───────────────┘                               │
│                  │ Cross-Domain Guidance                         │
│                  ▼                                               │
│           Feature Fusion                                         │
│         Output: (B, 128, 224, 224)                               │
└──────────────────────────┬───────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│  MODULE 2: Multi-Scale Convolution                              │
│  • Conv2d(128→64, k=1) + ReLU                                   │
│  • Depthwise Conv(64, k=3, dilation=2)                          │
│  • Pointwise Conv(64→64, k=1) + ReLU                            │
│         Output: (B, 64, 224, 224)                               │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│  MODULE 3: CSMIAM (Channel-Spatial Mutual Info Attention)       │
│  ┌────────────────────────────────────────────────────┐         │
│  │  Multi-Scale Branches (k=1, 3, 5)                  │         │
│  │  ├─ Depthwise Conv + CSMIAM                        │         │
│  │  ├─ Depthwise Conv + CSMIAM                        │         │
│  │  └─ Depthwise Conv + CSMIAM                        │         │
│  │                                                     │         │
│  │  Concat → Fusion Conv → Residual Connection        │         │
│  └────────────────────────────────────────────────────┘         │
│         Output: (B, 64, 224, 224)                               │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│  MODULE 4: Feature Fusion                                       │
│  • Conv2d(64→128, k=1)                                          │
│         Output: (B, 128, 224, 224)                              │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│  MODULE 5: Channel Projection                                   │
│  • Conv2d(128→3, k=1)                                           │
│         Output: (B, 3, 224, 224)                                │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│  MODULE 6: EfficientNet-B0 Backbone                             │
│  • MBConv blocks (Mobile Inverted Bottleneck)                   │
│  • Feature extraction layers                                    │
│         Output: (B, 1280, 7, 7)                                 │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│  MODULE 7: Probability Map Generator (chỉ khi use_decam=True)  │
│  • Conv2d(1280→2, k=1) + Softmax                               │
│         Output: (B, 2, 7, 7)                                    │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│  MODULE 8: DECAM (Dual Entropy Attention) - Training only       │
│  • Feature Entropy Calculation (FFT-based)                      │
│  • Prediction Entropy Calculation                               │
│  • Dual-threshold filtering (T_f, T_p)                          │
│  • Attention map generation                                     │
│         Output: (B, 1280, 7, 7) - weighted features             │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│  MODULE 9: Global Average Pooling                               │
│  • AdaptiveAvgPool2d(1, 1)                                      │
│         Output: (B, 1280, 1, 1)                                 │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│  MODULE 10: Flatten                                             │
│         Output: (B, 1280)                                       │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│  MODULE 11: Classifier (Linear Layer)                           │
│  • Linear(1280 → 2)                                             │
│         Output: (B, 2) - Logits [Real, Fake]                    │
└─────────────────────────────────────────────────────────────────┘
```

---

## 📊 CHI TIẾT TỪNG MODULE

### **MODULE 1: GSFTM (Gabor Spatial-Frequency Transformation Module)**

**File**: `network/GSFTM.py`

#### Mục đích
Trích xuất đặc trưng texture và tần số cao để phát hiện các artifact giả mạo không nhìn thấy được

#### Kiến trúc

##### 1.1 Spatial Gabor Path
```python
Input: (B, 3, 224, 224)
    ↓
For each channel:
    Convolve with Gabor filters
    • Scales: 5 (từ coarse đến fine)
    • Orientations: 8 (0°, 22.5°, 45°, ..., 157.5°)
    • Total filters: 5 × 8 = 40
    ↓
Output: (B, 40, 224, 224)
    ↓
Spatial Conv (1×1): 40 → 64 channels
    ↓
Output: (B, 64, 224, 224)
```

**Công thức Gabor kernel**:
```
G(x,y) = exp(-(x'² + γ²y'²)/(2σ²)) × cos(2π·x'/λ + ψ)

Trong đó:
- x' = x·cos(θ) + y·sin(θ)  (rotated x)
- y' = -x·sin(θ) + y·cos(θ) (rotated y)
- σ = λ/π (Gaussian envelope width)
- λ = 4 + 2s (wavelength, tăng theo scale s)
- θ = orientation angle
- γ = 0.5 (aspect ratio)
- ψ = 0 (phase offset)
```

##### 1.2 Frequency Gabor Path
```python
Input: (B, 3, 224, 224)
    ↓
For each channel:
    Apply FFT2D → (B, 1, H, W) complex
    ↓
    For each Gabor filter in frequency domain:
        Multiply: X_fft × H_gabor
        Extract amplitude: log(1 + |result|)
        Extract phase: angle(result)
    ↓
    Stack [amp_1, phase_1, amp_2, phase_2, ..., amp_40, phase_40]
    ↓
Output: (B, 80, 224, 224)  # 40 filters × 2 components
    ↓
Frequency Projection (1×1): 80 → 64 channels
    ↓
Output: (B, 64, 224, 224)
```

**Công thức Gabor frequency kernel**:
```
H(u,v) = exp(-0.5·((u'/σ_u)² + (v'/σ_v)²)) × exp(j·2π·u'/λ)

Trong đó:
- u' = u·cos(θ) + v·sin(θ)
- v' = -u·sin(θ) + v·cos(θ)
- u, v: frequency coordinates (từ fftfreq)
```

##### 1.3 Cross-Domain Guidance
```python
Spatial → Frequency guidance:
    Edge detection (Sobel) → Edge map E
    Frequency features ← Frequency features × E
    
Frequency → Spatial guidance:
    High-freq energy mask M ← FFT magnitude (corners only)
    Spatial features ← Spatial features × M × high_freq_weight
```

##### 1.4 Feature Fusion
```python
Concatenate: [Spatial_guided (64ch), Frequency_guided (64ch)]
    ↓
Conv 1×1: 128 → 128 channels
    ↓
Output: (B, 128, 224, 224)
```

#### Tham số quan trọng
- `num_scales`: 5 (số tỷ lệ Gabor)
- `num_orientations`: 8 (số hướng)
- `ksize`: 31 (kích thước kernel không gian)
- `high_freq_weight`: 0.8 (trọng số tần số cao)

#### Ý nghĩa
- Phát hiện **biên không liên tục** (discontinuities) ở khuôn mặt giả
- Phát hiện **texture bất thường** (unnatural texture)
- Phát hiện **artifact tần số cao** (compression, upsampling artifacts)

---

### **MODULE 2: Multi-Scale Convolution**

**File**: `network/G2DMNet.py` (lines 52-58)

```python
self.scale_conv = nn.Sequential(
    nn.Conv2d(128, 64, kernel_size=1, stride=1, padding=0),  # Pointwise
    nn.ReLU(inplace=True),
    nn.Conv2d(64, 64, kernel_size=3, padding=2, groups=64, dilation=2),  # Depthwise dilated
    nn.Conv2d(64, 64, kernel_size=1),  # Pointwise
    nn.ReLU(inplace=True)
)
```

#### Kích thước tensor
```
Input:  (B, 128, 224, 224)
   ↓ Conv 1×1 (128→64)
        (B, 64, 224, 224)
   ↓ ReLU
        (B, 64, 224, 224)
   ↓ Depthwise Conv 3×3, dilation=2, groups=64
        (B, 64, 224, 224)
   ↓ Conv 1×1 (64→64)
        (B, 64, 224, 224)
   ↓ ReLU
Output: (B, 64, 224, 224)
```

#### Ý nghĩa
- **Depthwise Convolution**: Giảm tham số (64× ít hơn standard conv)
- **Dilation=2**: Mở rộng receptive field mà không giảm resolution
- Tương tự **MobileNet** architecture pattern

---

### **MODULE 3: CSMIAM (Channel-Spatial Mutual Information Attention)**

**File**: `network/CSMIAM.py`

#### 3.1 Cơ chế Attention cơ bản

```python
Input: (B, C, H, W)

# 1. Channel statistics (global average per channel)
c = mean(x, dim=(2,3))  # (B, C, 1, 1)

# 2. Spatial statistics (average across channels)
s = mean(x, dim=1)  # (B, 1, H, W)

# 3. Mutual Information approximation (cosine similarity)
c_norm = normalize(c, dim=1)  # L2 normalize
s_norm = normalize(s, dim=1)
M = c_norm × s_norm  # Broadcasting → (B, C, H, W)

# 4. Channel attention weights
A_c = softmax(sum(M, dim=(2,3)))  # (B, C, 1, 1)

# 5. Spatial attention weights
A_s = softmax(sum(M, dim=1))  # (B, 1, H, W)

# 6. Apply joint attention
Output = x × A_c × A_s
```

#### 3.2 Multi-Scale CSMIAM

```python
Input: (B, 64, 224, 224)

Branch 1: Depthwise Conv (k=1) → CSMIAM → (B, 64, H, W)
Branch 2: Depthwise Conv (k=3) → CSMIAM → (B, 64, H, W)
Branch 3: Depthwise Conv (k=5) → CSMIAM → (B, 64, H, W)

Concatenate: (B, 192, H, W)
    ↓
Fusion Conv 1×1: 192 → 64
    ↓
Residual: + input
    ↓
BatchNorm + ReLU
    ↓
Output: (B, 64, 224, 224)
```

#### Ý nghĩa
- **Channel attention**: Chọn "kênh đặc trưng quan trọng" (ví dụ: kênh phát hiện mắt)
- **Spatial attention**: Chọn "vị trí quan trọng" (ví dụ: vùng mắt, miệng)
- **Mutual Information**: Tận dụng tương quan giữa kênh và không gian
- Tương tự **CBAM** nhưng dùng mutual info thay max/avg pooling

---

### **MODULE 4-6: Feature Extraction Pipeline**

```python
# Module 4: Fusion
Conv 1×1: 64 → 128 channels
(B, 64, 224, 224) → (B, 128, 224, 224)

# Module 5: Channel Projection
Conv 1×1: 128 → 3 channels
(B, 128, 224, 224) → (B, 3, 224, 224)

# Module 6: EfficientNet-B0
efficientnet_b0.features(input)
(B, 3, 224, 224) → (B, 1280, 7, 7)
```

**EfficientNet-B0 stages**:
```
Stage 1: MBConv1, k3×3, 224×224 → 112×112, 16ch
Stage 2: MBConv6, k3×3, 112×112 → 56×56, 24ch
Stage 3: MBConv6, k5×5, 56×56 → 28×28, 40ch
Stage 4: MBConv6, k3×3, 28×28 → 14×14, 80ch
Stage 5: MBConv6, k5×5, 14×14 → 14×14, 112ch
Stage 6: MBConv6, k5×5, 14×14 → 7×7, 192ch
Stage 7: MBConv6, k3×3, 7×7 → 7×7, 320ch
Stage 8: Conv 1×1, 7×7 → 7×7, 1280ch
```

---

### **MODULE 7: Probability Map Generator**

**File**: `network/G2DMNet.py` (lines 89-94)

```python
Input: (B, 1280, 7, 7) - EfficientNet features

Conv2d(1280 → 2, kernel=1)  # Per-pixel classification
    ↓
Softmax(dim=1)  # Normalize to probability
    ↓
Output: (B, 2, 7, 7)  # [P_real, P_fake] for each 7×7 location
```

#### Ý nghĩa
- Tạo **heatmap dự đoán** cho mỗi vị trí spatial
- Channel 0: Xác suất "Real" tại vị trí (i,j)
- Channel 1: Xác suất "Fake" tại vị trí (i,j)
- Dùng làm input cho DECAM module

---

### **MODULE 8: DECAM (Dual Entropy Cooperative Attention Module)**

**File**: `network/DECAM.py`

#### 8.1 Feature Entropy Calculation

```python
Input: F = (B, 1280, 7, 7)

# Step 1: FFT-based high-frequency enhancement
F_fft = fft2(F)  # (B, 1280, 7, 7) complex
F_fft_shifted = fftshift(F_fft)  # Center low frequencies

# Step 2: High-frequency mask (keep edges, suppress center)
high_freq_mask = ones(7, 7)
high_freq_mask[center_region] *= (1 - high_freq_weight)  # Reduce low-freq

# Step 3: Filter and inverse FFT
F_fft_high = F_fft_shifted × high_freq_mask
F_high = ifft2(ifftshift(F_fft_high)).real

# Step 4: Fuse original and high-freq
F_fused = (1 - w)·F + w·F_high  # w = high_freq_weight = 0.6
F_fused = L2_normalize(F_fused)

# Step 5: Calculate entropy
p_f = F_fused² / sum(F_fused², dim=1)  # Probability distribution
H_f = -sum(p_f × log(p_f), dim=1)  # (B, 7, 7) - Feature entropy
```

#### 8.2 Prediction Entropy Calculation

```python
Input: P = (B, 2, 7, 7) - Probability map

# Shannon entropy
H_p = -sum(P × log(P), dim=1)  # (B, 7, 7) - Prediction entropy
```

#### 8.3 Dual-Threshold Filtering

```python
# Create uncertainty mask
mask = (H_f >= T_f) AND (H_p >= T_p)  # (B, 7, 7) boolean

# T_f, T_p được tính từ training data:
#   - Chỉ dùng ảnh REAL
#   - Lấy percentile 90 của entropy distribution
```

#### 8.4 Attention Map Generation

```python
# Cooperative uncertainty
U = sqrt(H_f × H_p) × mask  # (B, 7, 7)

# Normalize
U_norm = U / max(U)

# Exponential weighting
A = exp(beta × U_norm)  # (B, 1, 7, 7) - Attention map

# Apply to features
F_weighted = F × A  # (B, 1280, 7, 7)
```

#### Tham số
- `T_f`: 7.1436 (feature entropy threshold - tính từ data)
- `T_p`: 0.6930 (prediction entropy threshold)
- `beta`: 1.0 (learnable parameter)
- `high_freq_weight`: 0.6

#### Ý nghĩa
- Tìm vùng **"khó phân loại"** (high uncertainty)
- Vùng có **entropy cao** thường là vùng giả mạo kém chất lượng
- **Dual entropy**: Kết hợp cả feature và prediction uncertainty
- Giúp model **focus vào vùng nghi ngờ** thay vì toàn bộ ảnh

---

### **MODULE 9-11: Classification Head**

```python
# Module 9: Global Average Pooling
Input: (B, 1280, 7, 7)
AdaptiveAvgPool2d(1, 1)
Output: (B, 1280, 1, 1)

# Module 10: Flatten
Output: (B, 1280)

# Module 11: Linear Classifier
Linear(1280 → 2)
Output: (B, 2) - [logit_real, logit_fake]
```

**Final prediction**:
```python
probs = softmax(logits)  # [P_real, P_fake]
prediction = argmax(probs)  # 0=Real, 1=Fake
```

---

## 🔢 TỔNG KẾT THAM SỐ

### Tensor Flow Summary
```
Layer                           Output Shape          Params
================================================================
Input                           (B, 3, 224, 224)      0
----------------------------------------------------------------
GSFTM                           (B, 128, 224, 224)    ~8K
  - Spatial Gabor               (B, 64, 224, 224)
  - Frequency Gabor             (B, 64, 224, 224)
  - Fusion                      (B, 128, 224, 224)
----------------------------------------------------------------
Scale Conv                      (B, 64, 224, 224)     ~9K
----------------------------------------------------------------
Multi-Scale CSMIAM              (B, 64, 224, 224)     ~45K
  - Branch k=1                  (B, 64, 224, 224)
  - Branch k=3                  (B, 64, 224, 224)
  - Branch k=5                  (B, 64, 224, 224)
  - Fusion                      (B, 64, 224, 224)
----------------------------------------------------------------
Fusion Conv                     (B, 128, 224, 224)    ~8K
----------------------------------------------------------------
Channel Projection              (B, 3, 224, 224)      ~384
----------------------------------------------------------------
EfficientNet-B0                 (B, 1280, 7, 7)       ~4M
----------------------------------------------------------------
Prob Head (if DECAM)            (B, 2, 7, 7)          ~2.5K
----------------------------------------------------------------
DECAM (if enabled)              (B, 1280, 7, 7)       1 (beta)
----------------------------------------------------------------
Classifier                      (B, 2)                ~2.5K
================================================================
Total params: ~4.1M (khi bật tất cả modules)
Trainable params: ~4.1M
================================================================
```

### Model Configurations

| Config | GSFTM | CSMIAM | DECAM | Params | Use Case |
|--------|-------|--------|-------|--------|----------|
| Pretrain | ❌ | ❌ | ❌ | ~4.0M | Phase 1: Basic features |
| Baseline | ✅ | ✅ | ❌ | ~4.07M | Simple model |
| Full | ✅ | ✅ | ✅ | ~4.07M | Phase 3: Best performance |

---

## 🎓 PHÂN TÍCH KỸ THUẬT

### 1. Tại sao dùng Gabor Filters?

**Ưu điểm**:
- Giống hệ thống thị giác con người (receptive fields in V1 cortex)
- Phát hiện **texture periodic patterns**
- Nhạy với **orientation và frequency**
- Hiệu quả với **compression artifacts**

**Nhược điểm**:
- Chi phí tính toán cao (40 filters)
- Cần điều chỉnh nhiều tham số (scales, orientations)

### 2. Tại sao dùng FFT trong GSFTM và DECAM?

**Lý thuyết**: Deepfake images có **frequency anomalies**
- Upsampling artifacts → high frequency noise
- GAN synthesis → specific frequency signatures
- Compression → blocking artifacts in DCT/FFT domain

**Bằng chứng từ papers**:
- *"Exposing Deep Fakes Using Inconsistent Head Poses"* (2018)
- *"FaceForensics++: Learning to Detect Manipulated Facial Images"* (2019)

### 3. Tại sao dùng Entropy?

**Feature Entropy (H_f)**:
- Đo "sự hỗn loạn" của features
- Vùng giả mạo thường có entropy cao (nhiễu, không tự nhiên)

**Prediction Entropy (H_p)**:
- Đo "độ không chắc chắn" của model
- Model không chắc chắn → vùng khó phân loại → có thể là vùng giả

**Dual Entropy**:
- Kết hợp cả 2 → robust hơn chỉ dùng 1 loại

### 4. Training Strategy: Tại sao 3 phases?

**Phase 1: Pretrain** (epochs 10)
- Học features tổng quát từ nhiều datasets
- Không dùng DECAM (vì chưa có threshold)
- Real:Fake = 7:3 (giảm overfitting)

**Phase 2: Calculate Thresholds**
- Tính T_f, T_p từ **chỉ ảnh REAL**
- Lý do: Muốn threshold cho "vùng bình thường"
- Dùng percentile 90 (không quá strict)

**Phase 3: Fine-tuning** (epochs 20)
- Bật DECAM với threshold đã tính
- Learning rate thấp (8e-6) để không phá hủy pretrained weights
- Focus vào hard samples (hard_sample_ratio=0.3)

---

## 🧪 SO SÁNH VỚI MÔ HÌNH KHÁC

### G2DMNet vs ResNet-50
| Aspect | G2DMNet | ResNet-50 |
|--------|---------|-----------|
| Params | 4.1M | 25.5M |
| Input features | Gabor + RGB | RGB only |
| Attention | CSMIAM + DECAM | None |
| Specialized for | Deepfake | General classification |

### G2DMNet vs Xception (FaceForensics++ baseline)
| Aspect | G2DMNet | Xception |
|--------|---------|----------|
| Params | 4.1M | 22.8M |
| Frequency analysis | Explicit (FFT) | Implicit (depthwise separable) |
| Uncertainty | DECAM | None |

---

## 📚 KEYWORDS ĐỂ TÌM PAPER TƯƠNG TỰ

1. **Gabor wavelets deepfake detection**
2. **Frequency domain face forgery**
3. **Attention mechanism deepfake**
4. **Uncertainty quantification fake detection**
5. **Multi-scale CNN deepfake**
6. **Cross-domain feature fusion**
7. **FaceForensics++ benchmark**

---

## 💡 GỢI Ý CẢI TIẾN

### 1. Thay Gabor bằng Learnable Filters
```python
# Thay fixed Gabor → learnable conv
self.learnable_gabor = nn.Conv2d(3, 128, kernel_size=31, padding=15)
```

### 2. Thêm Temporal Module (cho video)
```python
# Thêm 3D Conv hoặc LSTM
self.temporal = nn.LSTM(1280, 640, bidirectional=True)
```

### 3. Thay EfficientNet → Swin Transformer
```python
from transformers import SwinModel
self.backbone = SwinModel.from_pretrained("microsoft/swin-tiny-patch4-window7-224")
```

### 4. Thêm Explainability (GradCAM)
```python
from pytorch_grad_cam import GradCAM
cam = GradCAM(model, target_layer=model.features[-1])
```

---

**Kết thúc tài liệu kiến trúc**  
*Để thực nghiệm, xem file `EXPERIMENT_GUIDE.md`*
