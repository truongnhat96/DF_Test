# 🔄 Hướng dẫn Checkpoint & Resume Training

## Tổng quan

Hệ thống training đã được tích hợp checkpoint tự động để:
- ✅ Lưu tiến độ training mỗi epoch
- ✅ Tự động resume khi bị ngắt kết nối
- ✅ Bảo vệ tiến độ training trên Google Colab

## Cách hoạt động

### 📦 Checkpoint được lưu khi nào?

- **Mỗi epoch**: Sau mỗi epoch hoàn thành
- **Vị trí lưu**: Google Drive (với Colab) hoặc thư mục local
- **Nội dung**: Model weights, optimizer state, scheduler state, epoch hiện tại, best metric

### 📂 Cấu trúc Checkpoint Files

```
MyDrive/DeepFake_Models/{save_name}/
├── checkpoint_pretrain_*_latest.pth    ← Pretrain checkpoint
├── checkpoint_train_*_latest.pth       ← Train checkpoint
├── best_*.pth                          ← Best model (không phải checkpoint)
└── pretrained_*.pth                    ← Pretrained model (không phải checkpoint)
```

## Cách sử dụng

### 🚀 Training Lần Đầu

1. Mở notebook `train_colab.ipynb`
2. Chạy các cells setup và config
3. Đặt `resume_training=False` trong `get_colab_config()`:

```python
config = get_colab_config(
    drive_dataset_path=DATASET_PATH,
    save_name="Deepfakes_colab_v1",
    contrast_loss_weight=0.3,
    resume_training=False  # ← Training mới
)
```

4. Chạy cells training

### 🔄 Resume Training (Sau khi bị ngắt)

1. Mở lại notebook
2. Chạy lại từ đầu đến section "Cấu hình Training"
3. **Kiểm tra checkpoint** (chạy cell kiểm tra checkpoint):

```python
# Cell này sẽ list tất cả checkpoints có sẵn
# Tìm thấy checkpoint → Có thể resume
```

4. Đặt `resume_training=True`:

```python
config = get_colab_config(
    drive_dataset_path=DATASET_PATH,
    save_name="Deepfakes_colab_v1",
    contrast_loss_weight=0.3,
    resume_training=True  # ← Resume từ checkpoint
)
```

5. Chạy lại cell training → Tự động tiếp tục từ epoch cuối

## Ví dụ Thực tế

### Scenario 1: Pretrain Bị Ngắt Ở Epoch 7/10

```python
# Trước khi bị ngắt:
# Epoch [7/10] - Checkpoint đã lưu

# Sau khi kết nối lại:
config = get_colab_config(
    resume_training=True  # Đặt True
)

pretrained_model_path = run_pretrain(config, device)
# → Tự động load checkpoint epoch 7
# → Tiếp tục từ epoch 8
```

### Scenario 2: Train Bị Ngắt Ở Epoch 15/20

```python
# Sau khi kết nối lại:
config = get_colab_config(
    resume_training=True
)

# Nếu pretrain đã xong, chỉ cần chạy train
best_model_path = run_train(config, device, pretrained_model_path)
# → Tự động load checkpoint epoch 15
# → Tiếp tục từ epoch 16
```

### Scenario 3: Muốn Train Lại Từ Đầu

```python
# Xóa checkpoint cũ (nếu muốn)
!rm /content/drive/MyDrive/DeepFake_Models/{save_name}/checkpoint_*.pth

# Hoặc đơn giản đặt resume_training=False
config = get_colab_config(
    resume_training=False  # Training mới
)
```

## Lưu ý Quan Trọng

### ⚠️ Config phải giống nhau

Khi resume, sử dụng **cùng config** với lần training trước:
- ✅ Same `save_name`
- ✅ Same `batch_size`
- ✅ Same `learning_rate`
- ✅ Same model architecture settings

### 🔍 Kiểm tra Checkpoint Trước Khi Resume

```python
import torch

checkpoint_path = "/path/to/checkpoint.pth"
checkpoint = torch.load(checkpoint_path)

print(f"Epoch: {checkpoint['epoch']}")
print(f"Best metric: {checkpoint['best_metric']}")
# Kiểm tra config nếu có
if 'config' in checkpoint:
    print(f"Config: {checkpoint['config']}")
```

### 💾 Best Model vs Checkpoint

- **Checkpoint** (`checkpoint_*.pth`): 
  - Lưu mỗi epoch
  - Dùng để resume training
  - Chứa optimizer state, scheduler state
  
- **Best Model** (`best_*.pth`):
  - Chỉ lưu khi có improvement
  - Dùng để inference/testing
  - Chỉ chứa model weights

## Troubleshooting

### ❌ Lỗi: "Checkpoint file not found"

**Nguyên nhân**: Checkpoint chưa được tạo hoặc đường dẫn sai

**Giải pháp**:
```python
# Kiểm tra checkpoint có tồn tại
import os
checkpoint_path = "/path/to/checkpoint.pth"
print(f"Exists: {os.path.exists(checkpoint_path)}")

# Nếu không tồn tại → Đặt resume_training=False
```

### ❌ Lỗi: "Size mismatch when loading checkpoint"

**Nguyên nhân**: Model architecture khác với lúc lưu checkpoint

**Giải pháp**:
- Kiểm tra config: `use_gsftm`, `use_csmiam`, `use_decam`
- Phải giống nhau giữa lần lưu và lần load

### ❌ Session Timeout Liên Tục

**Giải pháp**:
1. Sử dụng Colab Pro (session dài hơn)
2. Giảm `batch_size` để training nhanh hơn
3. Giảm `epochs` cho từng lần chạy
4. Sử dụng keep-alive script (xem `COLAB_WEB_GUIDE.md`)

## Tips & Best Practices

### ✅ Nên làm

- Kiểm tra checkpoint trước khi resume
- Backup checkpoint quan trọng
- Monitor training progress qua TensorBoard
- Test best model thường xuyên

### ❌ Không nên

- Thay đổi config khi resume
- Xóa checkpoint khi training chưa xong
- Resume checkpoint từ model architecture khác
- Quên mount Google Drive khi resume

## Code Reference

### Hàm Chính

```python
# train.py

def save_checkpoint(epoch, model, optimizer, scheduler, best_metric, checkpoint_path, config=None):
    """Lưu checkpoint"""
    
def load_checkpoint(checkpoint_path, model, optimizer=None, scheduler=None, device='cuda'):
    """Load checkpoint và trả về start_epoch, best_metric"""
    
def run_pretrain(config, device):
    """Wrapper cho pretrain với checkpoint support"""
    
def run_train(config, device, pretrained_model_path=None):
    """Wrapper cho train với checkpoint support"""
```

### API

```python
# Config với resume support
config = get_colab_config(
    drive_dataset_path='/path/to/dataset',
    save_name="experiment_name",
    resume_training=True/False  # ← Resume flag
)

# Pretrain với auto-resume
pretrained_path = run_pretrain(config, device)

# Train với auto-resume
best_model_path = run_train(config, device, pretrained_path)

# Full training với auto-resume
best_model_path = run_full_training(config, device)
```

## FAQ

**Q: Checkpoint có ảnh hưởng đến kết quả training không?**  
A: Không. Resume từ checkpoint cho kết quả giống hệt training liên tục.

**Q: Checkpoint có tốn nhiều dung lượng không?**  
A: Mỗi checkpoint ~500MB-1GB tùy model size. Chỉ giữ checkpoint cuối cùng.

**Q: Có thể resume từ checkpoint sang máy khác không?**  
A: Có, nếu có cùng model architecture và dependencies.

**Q: Có cần xóa checkpoint sau khi training xong không?**  
A: Có thể xóa để tiết kiệm dung lượng, nhưng nên giữ best model.

**Q: Có thể resume từ best model không?**  
A: Không. Best model chỉ chứa weights, không có optimizer state. Cần checkpoint.

---

💡 **Tip**: Luôn đặt `resume_training=True` khi training trên Colab để tự động resume nếu bị ngắt!
