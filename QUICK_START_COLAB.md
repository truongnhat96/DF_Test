# 🚀 Quick Start Guide - Google Colab Training

## Option 1: Sử dụng Google Colab Web Interface (Đơn giản nhất)

### Bước 1: Upload Project lên Google Drive
```bash
# Trên máy local, chạy script upload
python upload_to_drive.py
```

Hoặc upload thủ công:
1. Mở Google Drive
2. Tạo folder `DeepFake-Detection`
3. Upload toàn bộ project vào folder này

### Bước 2: Upload Dataset lên Google Drive
Tạo cấu trúc:
```
MyDrive/
├── DeepFake-Detection/          # Project files
└── DeepFake_Dataset/            # Dataset
    ├── DeepFakes/
    │   ├── REAL/                ← Viết HOA
    │   │   ├── video1/          ← Folder chứa frames từ 1 video
    │   │   │   ├── 001.jpg
    │   │   │   ├── 002.jpg
    │   │   │   └── ...
    │   │   ├── video2/
    │   │   └── ...
    │   └── FAKE/
    │       └── (same structure)
    ├── FaceShifter/
    │   ├── REAL/
    │   └── FAKE/
    ├── FaceSwap/
    └── ...
```

**⚠️ Quan trọng:**
- Thư mục phải là `REAL` và `FAKE` (VIẾT HOA)
- Bên trong REAL/FAKE là các folder video
- Mỗi folder video chứa các frame ảnh từ 1 video

### Bước 3: Mở Colab và Train
1. Truy cập: https://colab.research.google.com
2. File → Upload notebook → Chọn `train_colab.ipynb` từ Drive
3. Runtime → Change runtime type → GPU
4. Chạy từng cell theo thứ tự

---

## Option 2: Sử dụng VS Code với Jupyter (Nâng cao)

### Yêu cầu:
- VS Code đã cài sẵn
- Extension Jupyter đã được cài đặt

### Các bước:

#### 1. Mở Project trong VS Code
```bash
code .
```

#### 2. Mở Notebook
- Mở file `train_colab.ipynb`
- VS Code sẽ tự động kích hoạt Jupyter

#### 3. Chọn Kernel

**Option A: Kết nối Colab Runtime (Khuyến nghị)**
1. Truy cập Colab: https://colab.research.google.com
2. Tạo notebook mới
3. Runtime → Manage sessions → Copy URL
4. Trong VS Code: 
   - Click "Select Kernel" 
   - → "Existing Jupyter Server"
   - → Paste URL

**Option B: Sử dụng Local Kernel**
1. Cài đặt môi trường Python local:
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# hoặc
venv\Scripts\activate     # Windows
pip install -r requirements.txt
```

2. Chọn kernel: Python từ venv

#### 4. Chạy Notebook
- Chạy từng cell: `Ctrl/Cmd + Enter`
- Chạy tất cả: `Ctrl/Cmd + Shift + P` → "Run All"

---

## Option 3: Command Line (Cho Pro Users)

### 1. Chạy trực tiếp train.py

```bash
# Cấu hình cho local training
python train.py
```

### 2. Sử dụng config_colab.py cho local
```python
from config_colab import get_colab_config

# Sửa đường dẫn dataset cho local
config = get_colab_config(
    drive_dataset_path='D:/NCKH/dataSet',  # Local path
    save_name="Deepfakes_local"
)
```

### 3. Train với custom config
```bash
python train.py --config custom_config.py --gpu 0
```

---

## 🔧 Cấu hình Nhanh

### Thay đổi Dataset Path
Trong notebook hoặc config:
```python
DATASET_PATH = '/content/drive/MyDrive/Your_Dataset_Folder'
```

### Thay đổi Hyperparameters
```python
config['batch_size'] = 32
config['pretrain_epochs'] = 15
config['train_epochs'] = 25
config['pretrain_lr'] = 2e-4
config['train_lr'] = 1e-5
```

### Thay đổi Model Components
```python
config['use_gsftm'] = True
config['use_csmiam'] = True
config['use_decam'] = True
```

---

## 📊 Monitoring Training

### TensorBoard
```python
# Trong notebook
%load_ext tensorboard
%tensorboard --logdir {config['log_dir']}
```

### Hoặc local:
```bash
tensorboard --logdir logs/
```

---

## 🎯 Next Steps

1. ✅ Setup xong? → Chạy pretrain
2. ✅ Pretrain xong? → Chạy train
3. ✅ Train xong? → Test model
4. ✅ Test xong? → Download models

Chi tiết hướng dẫn: Xem [README_COLAB.md](README_COLAB.md)

---

## ⚡ Troubleshooting

| Lỗi | Giải pháp |
|-----|-----------|
| No GPU | Runtime → Change runtime type → GPU |
| Out of Memory | Giảm `batch_size` |
| Module not found | Chạy lại cell install dependencies |
| Dataset not found | Kiểm tra `DATASET_PATH` |

Chi tiết troubleshooting: Xem [README_COLAB.md#troubleshooting](README_COLAB.md#5-troubleshooting)

---

**Happy Training! 🚀**
