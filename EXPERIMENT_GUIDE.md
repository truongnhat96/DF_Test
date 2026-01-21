# 🧪 HƯỚNG DẪN THỰC NGHIỆM - ABLATION STUDY & MODEL COMPARISON

> **Mục đích**: Hiểu ảnh hưởng của từng module thông qua thực nghiệm  
> **Phương pháp**: Ablation Study - Tắt từng thành phần và đo performance

---

## 📋 MỤC LỤC THỰC NGHIỆM

1. [Ablation Study - Tắt từng Module](#1-ablation-study---tắt-từng-module)
2. [Baseline Models Comparison](#2-baseline-models-comparison)
3. [Hyperparameter Tuning](#3-hyperparameter-tuning)
4. [Visualization & Analysis](#4-visualization--analysis)
5. [Cross-Dataset Evaluation](#5-cross-dataset-evaluation)

---

## 1. ABLATION STUDY - TẮT TỪNG MODULE

### 🎯 Mục tiêu
Đo lường **đóng góp của từng module** vào performance tổng thể

### 📍 File cần chỉnh sửa: `utils/config.py`

### Thực nghiệm 1: Tắt GSFTM

**File**: [`utils/config.py`](utils/config.py) (dòng 44)

```python
# TRƯỚC (Full model)
'use_gsftm': True,

# SAU (Tắt GSFTM)
'use_gsftm': False,  # ← THAY ĐỔI
```

**Kỳ vọng**:
- ✅ Giảm thời gian training (~20-30%)
- ❌ Giảm AUC khoảng 2-4% (mất khả năng phát hiện frequency artifacts)
- ❌ Kém hơn trên datasets có compression cao (DFDC, WildDeepfake)

**Cách chạy**:
```bash
python train.py
```

**Cách đánh giá**:
```bash
python test.py
# So sánh AUC, F1 với model đầy đủ
```

---

### Thực nghiệm 2: Tắt CSMIAM

**File**: [`utils/config.py`](utils/config.py) (dòng 45)

```python
# TRƯỚC
'use_csmiam': True,

# SAU
'use_csmiam': False,  # ← THAY ĐỔI
```

**Kỳ vọng**:
- ✅ Giảm thời gian training (~10-15%)
- ❌ Giảm AUC khoảng 1-3% (mất attention mechanism)
- ❌ Kém hơn khi khuôn mặt có background nhiễu

**Insight**:
- Nếu performance giảm ít → attention không quan trọng với dataset này
- Nếu giảm nhiều → dataset cần focus vào vùng cụ thể

---

### Thực nghiệm 3: Tắt DECAM

**File**: [`utils/config.py`](utils/config.py) (dòng 46)

```python
# TRƯỚC
'use_decam': True,

# SAU
'use_decam': False,  # ← THAY ĐỔI
```

**Kỳ vọng**:
- ✅ Bỏ qua Phase 2 (tính threshold) → nhanh hơn
- ❌ Giảm AUC khoảng 1-2% (mất uncertainty-based attention)
- ❌ Kém hơn với hard samples (deepfakes chất lượng cao)

**Lưu ý**:
- DECAM chỉ hoạt động trong training phase
- Cần so sánh với pretrained model (Phase 1) để thấy rõ tác dụng

---

### Thực nghiệm 4: Tắt TẤT CẢ (Baseline EfficientNet-B0)

**File**: [`utils/config.py`](utils/config.py)

```python
'use_gsftm': False,   # ← Tắt
'use_csmiam': False,  # ← Tắt
'use_decam': False,   # ← Tắt
```

**Kỳ vọng**:
- ✅ Model đơn giản nhất, nhanh nhất
- ❌ Giảm AUC khoảng 5-8% so với full model
- **Đây là BASELINE để so sánh**

**So sánh**:
| Configuration | AUC (dự đoán) | Training Time | Use Case |
|---------------|---------------|---------------|----------|
| Baseline (None) | ~85-88% | 1x | Quick prototype |
| +GSFTM | ~88-91% | 1.3x | Frequency-sensitive |
| +CSMIAM | ~86-89% | 1.1x | Spatial attention |
| +DECAM | ~87-90% | 1.05x | Hard samples |
| **Full (All)** | **~92-95%** | 1.4x | Best performance |

---

### Thực nghiệm 5: Kết hợp từng cặp

**Bảng thực nghiệm**:

| ID | GSFTM | CSMIAM | DECAM | Mục đích |
|----|-------|--------|-------|----------|
| E1 | ✅ | ❌ | ❌ | Đo riêng GSFTM |
| E2 | ❌ | ✅ | ❌ | Đo riêng CSMIAM |
| E3 | ❌ | ❌ | ✅ | Đo riêng DECAM |
| E4 | ✅ | ✅ | ❌ | GSFTM + CSMIAM |
| E5 | ✅ | ❌ | ✅ | GSFTM + DECAM |
| E6 | ❌ | ✅ | ✅ | CSMIAM + DECAM |
| E7 | ✅ | ✅ | ✅ | Full model |

**Script tự động** (tạo file mới):

```python
# experiments/run_ablation.py
import subprocess
import json

configs = [
    {'gsftm': False, 'csmiam': False, 'decam': False, 'name': 'baseline'},
    {'gsftm': True,  'csmiam': False, 'decam': False, 'name': 'gsftm_only'},
    {'gsftm': False, 'csmiam': True,  'decam': False, 'name': 'csmiam_only'},
    {'gsftm': False, 'csmiam': False, 'decam': True,  'name': 'decam_only'},
    {'gsftm': True,  'csmiam': True,  'decam': False, 'name': 'gsftm_csmiam'},
    {'gsftm': True,  'csmiam': False, 'decam': True,  'name': 'gsftm_decam'},
    {'gsftm': False, 'csmiam': True,  'decam': True,  'name': 'csmiam_decam'},
    {'gsftm': True,  'csmiam': True,  'decam': True,  'name': 'full'},
]

results = []
for config in configs:
    # Modify config.py programmatically
    # Run training
    # Run evaluation
    # Save results
    pass
```

---

## 2. BASELINE MODELS COMPARISON

### 🎯 Mục tiêu
So sánh G2DMNet với các mô hình phổ biến

### 📍 File cần tạo: `models/baseline_models.py`

### Baseline 1: ResNet-50

**Tạo file mới**: `models/baseline_models.py`

```python
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights

class ResNet50Baseline(nn.Module):
    """ResNet-50 baseline cho deepfake detection"""
    def __init__(self, num_classes=2):
        super().__init__()
        self.resnet = resnet50(weights=ResNet50_Weights.DEFAULT)
        # Thay FC layer cuối
        self.resnet.fc = nn.Linear(2048, num_classes)
    
    def forward(self, x):
        logits = self.resnet(x)
        return logits, None  # Return None for features (compatibility)

# Sử dụng trong train.py:
# from models.baseline_models import ResNet50Baseline
# model = ResNet50Baseline(num_classes=2)
```

**Cách chạy**:
1. Import trong `train.py`:
```python
from models.baseline_models import ResNet50Baseline
# Thay dòng 138 (pretrain_model function):
model = ResNet50Baseline(num_classes=2).to(device)
```

2. Chạy training:
```bash
python train.py
```

---

### Baseline 2: Xception (FaceForensics++ baseline)

```python
# Thêm vào models/baseline_models.py
from torchvision.models import Xception

class XceptionBaseline(nn.Module):
    """Xception baseline - từ FaceForensics++ paper"""
    def __init__(self, num_classes=2):
        super().__init__()
        # Load pretrained Xception
        import timm
        self.xception = timm.create_model('xception', pretrained=True)
        self.xception.fc = nn.Linear(2048, num_classes)
    
    def forward(self, x):
        logits = self.xception(x)
        return logits, None
```

**Install timm**:
```bash
pip install timm
```

---

### Baseline 3: Vision Transformer (ViT)

```python
# Thêm vào models/baseline_models.py
from transformers import ViTModel, ViTConfig

class ViTBaseline(nn.Module):
    """Vision Transformer baseline"""
    def __init__(self, num_classes=2):
        super().__init__()
        self.vit = ViTModel.from_pretrained('google/vit-base-patch16-224')
        self.classifier = nn.Linear(768, num_classes)
    
    def forward(self, x):
        outputs = self.vit(x)
        logits = self.classifier(outputs.last_hidden_state[:, 0])
        return logits, None
```

**Install transformers**:
```bash
pip install transformers
```

---

### Bảng so sánh dự kiến

| Model | Params | FLOPs | AUC (Deepfakes) | Training Time | Inference Speed |
|-------|--------|-------|-----------------|---------------|-----------------|
| **G2DMNet (Full)** | 4.1M | ~0.5G | **~92-95%** | 1.4x | ~30 FPS |
| ResNet-50 | 25.5M | ~4.1G | ~88-90% | 1x | ~50 FPS |
| Xception | 22.8M | ~8.4G | ~90-92% | 1.2x | ~40 FPS |
| ViT-Base | 86M | ~17G | ~89-91% | 2x | ~20 FPS |
| EfficientNet-B0 | 5.3M | ~0.4G | ~85-88% | 0.8x | ~60 FPS |

---

## 3. HYPERPARAMETER TUNING

### 📍 File điều chỉnh: `utils/config.py`

### Experiment Group 1: Learning Rate

**File**: `utils/config.py` (dòng 53-54)

```python
# Thử nghiệm các giá trị
'pretrain_lr': [1e-4, 1.5e-4, 2e-4],  # Default: 1.5e-4
'train_lr': [5e-6, 8e-6, 1e-5],       # Default: 8e-6
```

**Cách test**:
```python
# experiments/tune_lr.py
for pretrain_lr in [1e-4, 1.5e-4, 2e-4]:
    for train_lr in [5e-6, 8e-6, 1e-5]:
        config = get_config(pretrain_lr=pretrain_lr, train_lr=train_lr)
        # Train và log kết quả
```

---

### Experiment Group 2: Batch Size

**File**: `utils/config.py` (dòng 51)

```python
'batch_size': [8, 16, 32, 64],  # Default: 16
```

**Ảnh hưởng**:
- Batch size nhỏ (8): Training chậm, có thể generalize tốt hơn
- Batch size lớn (64): Training nhanh, cần GPU lớn (>12GB)

---

### Experiment Group 3: GSFTM Parameters

**File**: `network/GSFTM.py` (dòng 11-17)

```python
# Trong __init__:
num_scales=[3, 5, 7],           # Default: 5
num_orientations=[4, 8, 12],    # Default: 8
high_freq_weight=[0.6, 0.8, 1.0],  # Default: 0.8
```

**Test ảnh hưởng**:
```python
# experiments/tune_gabor.py
for scales in [3, 5, 7]:
    for orients in [4, 8, 12]:
        gsftm = GSFTM(num_scales=scales, num_orientations=orients)
        # Đo accuracy và training time
```

---

### Experiment Group 4: DECAM Thresholds

**File**: `train.py` (dòng 317)

```python
# Thử nghiệm các percentile khác nhau
T_f, T_p = calculate_tf_tp(
    percentile=[80, 85, 90, 95],  # Default: 90
)
```

**Phân tích**:
- Percentile thấp (80): Nhiều vùng được chú ý hơn → có thể overfit
- Percentile cao (95): Ít vùng được chú ý → có thể underfit

---

### Experiment Group 5: Data Augmentation

**File**: `utils/config.py` (dòng 35-36)

```python
'pretrain_real_ratio': [0.5, 0.7, 0.9],  # Default: 0.7
'hard_sample_ratio': [0.1, 0.3, 0.5],    # Default: 0.3
```

**Ý nghĩa**:
- `pretrain_real_ratio`: Tỷ lệ Real/Fake trong pretrain
  - Cao (0.9): Model thiên về Real → giảm False Positive
  - Thấp (0.5): Balanced → tốt cho generalization
  
- `hard_sample_ratio`: Tỷ lệ hard samples (khó phân loại)
  - Cao (0.5): Model học tốt edge cases
  - Thấp (0.1): Training ổn định hơn

---

## 4. VISUALIZATION & ANALYSIS

### 📍 File tạo mới: `tools/visualize.py`

### Tool 1: Visualize Feature Maps

```python
import torch
import matplotlib.pyplot as plt
import numpy as np
from network.G2DMNet import G2DMNet

def visualize_feature_maps(model, image_path, save_path='visualizations/'):
    """Visualize intermediate feature maps"""
    model.eval()
    
    # Load image
    from PIL import Image
    from torchvision import transforms
    img = Image.open(image_path)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    x = transform(img).unsqueeze(0)
    
    # Hook to capture intermediate outputs
    features = {}
    def hook_fn(name):
        def hook(module, input, output):
            features[name] = output.detach()
        return hook
    
    # Register hooks
    model.gsftm.register_forward_hook(hook_fn('gsftm'))
    model.csmiam.register_forward_hook(hook_fn('csmiam'))
    model.features.register_forward_hook(hook_fn('efficientnet'))
    
    # Forward pass
    with torch.no_grad():
        _ = model(x)
    
    # Visualize
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # GSFTM features (first 6 channels)
    gsftm_feat = features['gsftm'][0, :6].cpu().numpy()
    for i in range(6):
        axes[i//3, i%3].imshow(gsftm_feat[i], cmap='viridis')
        axes[i//3, i%3].set_title(f'GSFTM Channel {i}')
        axes[i//3, i%3].axis('off')
    
    plt.savefig(f'{save_path}/feature_maps.png')
    print(f"Saved to {save_path}/feature_maps.png")

# Sử dụng:
# model = G2DMNet(...)
# model.load_state_dict(torch.load('model/best_model.pth'))
# visualize_feature_maps(model, 'test_images/real_face.jpg')
```

---

### Tool 2: Visualize DECAM Attention

```python
def visualize_decam_attention(model, image_path, save_path='visualizations/'):
    """Visualize DECAM attention maps"""
    model.eval()
    
    # Load and preprocess
    from PIL import Image
    from torchvision import transforms
    import cv2
    
    img = Image.open(image_path)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    x = transform(img).unsqueeze(0)
    
    # Get attention map
    with torch.no_grad():
        _, features, prob_map = model.extract_features(x)
        if model.decam:
            _, attention = model.decam(features, prob_map)
            attention = attention[0].cpu().numpy()  # (7, 7)
            
            # Resize to image size
            attention_resized = cv2.resize(attention, (224, 224))
            
            # Overlay on original image
            img_np = np.array(img.resize((224, 224)))
            heatmap = cv2.applyColorMap(
                (attention_resized * 255).astype(np.uint8), 
                cv2.COLORMAP_JET
            )
            overlay = cv2.addWeighted(img_np, 0.6, heatmap, 0.4, 0)
            
            # Save
            plt.figure(figsize=(15, 5))
            plt.subplot(1, 3, 1)
            plt.imshow(img_np)
            plt.title('Original Image')
            plt.axis('off')
            
            plt.subplot(1, 3, 2)
            plt.imshow(attention_resized, cmap='hot')
            plt.title('DECAM Attention Map')
            plt.axis('off')
            
            plt.subplot(1, 3, 3)
            plt.imshow(overlay)
            plt.title('Overlay')
            plt.axis('off')
            
            plt.savefig(f'{save_path}/decam_attention.png')
            print(f"Saved to {save_path}/decam_attention.png")

# Sử dụng:
# visualize_decam_attention(model, 'test_images/fake_face.jpg')
```

---

### Tool 3: Compare Predictions

```python
def compare_models(models_dict, image_path):
    """
    So sánh predictions của nhiều models
    
    Args:
        models_dict: {'model_name': model_instance}
        image_path: đường dẫn ảnh test
    """
    from torchvision import transforms
    from PIL import Image
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    img = Image.open(image_path)
    x = transform(img).unsqueeze(0)
    
    results = {}
    for name, model in models_dict.items():
        model.eval()
        with torch.no_grad():
            logits, _ = model(x)
            probs = torch.softmax(logits, dim=1)
            pred = probs.argmax(1).item()
            confidence = probs[0, pred].item()
            
            results[name] = {
                'prediction': 'FAKE' if pred == 1 else 'REAL',
                'confidence': confidence,
                'prob_real': probs[0, 0].item(),
                'prob_fake': probs[0, 1].item(),
            }
    
    # Print results
    print(f"\nImage: {image_path}")
    print("-" * 60)
    for name, res in results.items():
        print(f"{name:20s} | {res['prediction']:4s} | "
              f"Confidence: {res['confidence']:.2%} | "
              f"Real: {res['prob_real']:.2%} Fake: {res['prob_fake']:.2%}")

# Sử dụng:
# models = {
#     'Full': full_model,
#     'No GSFTM': no_gsftm_model,
#     'No DECAM': no_decam_model,
#     'Baseline': baseline_model,
# }
# compare_models(models, 'test_images/suspicious_face.jpg')
```

---

## 5. CROSS-DATASET EVALUATION

### 🎯 Mục tiêu
Đánh giá **khả năng generalization** của model

### Chiến lược test

#### Test 1: Train on A, Test on B
```python
# Train on Deepfakes, test on Face2Face
train_datasets = ["F:/STAR/dataSet/DataSets_image/Deepfakes"]
test_datasets = ["F:/STAR/dataSet/DataSets_image/Face2Face"]
```

**Kỳ vọng**: AUC giảm 5-10% (do domain shift)

#### Test 2: Train on Multiple, Test on Unseen
```python
# Train on FF++, test on Celeb-DF
train_datasets = [
    "Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"
]
test_datasets = ["Celeb-DF"]
```

**Kỳ vọng**: Tốt hơn Test 1 nhờ multi-domain training

#### Test 3: Wild Deepfakes
```python
# Test on WildDeepfake (in-the-wild data)
test_datasets = ["WildDeepfake"]
```

**Kỳ vọng**: Challenging nhất, AUC có thể giảm 10-15%

---

### 📍 File để chạy: `experiments/cross_dataset_eval.py`

```python
import sys
sys.path.append('..')
from test import evaluate_multiple_datasets

# Định nghĩa các experiments
experiments = [
    {
        'name': 'Train_Deepfakes_Test_Face2Face',
        'train': ['Deepfakes'],
        'test': ['Face2Face'],
    },
    {
        'name': 'Train_FF++_Test_CelebDF',
        'train': ['Deepfakes', 'Face2Face', 'FaceSwap', 'NeuralTextures'],
        'test': ['CelebDF'],
    },
    {
        'name': 'Train_FF++_Test_Wild',
        'train': ['Deepfakes', 'Face2Face', 'FaceSwap'],
        'test': ['WildDeepfake'],
    },
]

results = []
for exp in experiments:
    print(f"\n{'='*60}")
    print(f"Experiment: {exp['name']}")
    print(f"{'='*60}")
    
    # Train model
    # ...
    
    # Evaluate
    metrics = evaluate_multiple_datasets(
        test_datasets=exp['test'],
        model_save_name=exp['name'],
        device='cuda',
        train_datasets=exp['train']
    )
    results.append({
        'experiment': exp['name'],
        'metrics': metrics
    })

# Save results
import json
with open('cross_dataset_results.json', 'w') as f:
    json.dump(results, f, indent=2)
```

---

## 📊 TEMPLATE BÁOCÁO KẾT QUẢ

### File: `results/experiment_report_template.md`

```markdown
# Experiment Report: [Tên thử nghiệm]

## 1. Mục tiêu
[Mô tả mục tiêu]

## 2. Cấu hình
- **Model**: G2DMNet
- **Modules**: GSFTM=[True/False], CSMIAM=[True/False], DECAM=[True/False]
- **Dataset**: 
  - Train: [...]
  - Val: [...]
  - Test: [...]
- **Hyperparameters**:
  - Batch size: 16
  - Learning rate: pretrain=1.5e-4, train=8e-6
  - Epochs: pretrain=10, train=20

## 3. Kết quả

### Test on [Dataset Name]
| Metric | Value |
|--------|-------|
| Accuracy | XX.XX% |
| AUC-ROC | XX.XX% |
| F1 Score | XX.XX% |
| Recall | XX.XX% |
| Precision | XX.XX% |

### Confusion Matrix
```
              Predicted
              Real  Fake
Actual Real   TP    FP
       Fake   FN    TN
```

## 4. Phân tích
[Phân tích kết quả, so sánh với baseline]

## 5. Kết luận
[Kết luận và recommendations]
```

---

## 🚀 QUICK START - CHẠY THỰC NGHIỆM ĐẦU TIÊN

### Bước 1: Tắt GSFTM để test

```bash
# Mở utils/config.py
# Sửa dòng 44: 'use_gsftm': False

# Chạy training
python train.py

# Chạy evaluation
python test.py
```

### Bước 2: So sánh với Full model

```bash
# Sửa lại utils/config.py
# Dòng 44: 'use_gsftm': True

# Train lại
python train.py

# Test
python test.py
```

### Bước 3: So sánh kết quả

Xem file `evaluation_results/*.json` để so sánh AUC

---

## 📚 CHECKLIST THỰC NGHIỆM

### Ablation Study
- [ ] Baseline (tất cả tắt)
- [ ] +GSFTM only
- [ ] +CSMIAM only
- [ ] +DECAM only
- [ ] Full model (tất cả bật)

### Baseline Comparison
- [ ] ResNet-50
- [ ] EfficientNet-B0 only
- [ ] Xception
- [ ] G2DMNet (Full)

### Hyperparameter Tuning
- [ ] Learning rate: [1e-4, 1.5e-4, 2e-4]
- [ ] Batch size: [8, 16, 32]
- [ ] DECAM percentile: [80, 85, 90, 95]

### Cross-Dataset
- [ ] Train on Deepfakes → Test on Face2Face
- [ ] Train on FF++ → Test on Celeb-DF
- [ ] Train on FF++ → Test on WildDeepfake

### Visualization
- [ ] Feature maps visualization
- [ ] DECAM attention maps
- [ ] GradCAM heatmaps
- [ ] t-SNE embedding visualization

---

## 💡 TIPS & TRICKS

### 1. Lưu nhiều checkpoints
```python
# Trong train.py, thêm:
if epoch % 5 == 0:
    torch.save(model.state_dict(), f'checkpoints/epoch_{epoch}.pth')
```

### 2. TensorBoard cho so sánh
```bash
# Mở nhiều runs cùng lúc
tensorboard --logdir=logs/ --port=6006

# Trong browser, chọn multiple runs để compare
```

### 3. Tự động hóa experiments
```python
# experiments/auto_ablation.py
configs = [...]
for config in configs:
    modify_config_file(config)
    run_command('python train.py')
    run_command('python test.py')
    save_results(config)
```

### 4. GPU Memory Management
```python
# Nếu bị OOM (Out of Memory):
# 1. Giảm batch size trong config.py
# 2. Thêm vào train.py:
import gc
torch.cuda.empty_cache()
gc.collect()
```

---

**Kết thúc hướng dẫn thực nghiệm**  
*Để hiểu kiến trúc, xem file `ARCHITECTURE_DOCUMENTATION.md`*
