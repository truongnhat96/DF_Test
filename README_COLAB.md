# 🎭 Hướng dẫn Train DeepFake Detection trên Google Colab

## 📋 Mục lục
1. [Chuẩn bị Dataset](#1-chuẩn-bị-dataset)
2. [Setup Project](#2-setup-project)
3. [Train trên Colab](#3-train-trên-colab)
4. [Train trên VS Code với Colab](#4-train-trên-vs-code-với-colab)
5. [Troubleshooting](#5-troubleshooting)

---

## 1. Chuẩn bị Dataset

### 1.1. Cấu trúc Dataset
Upload dataset lên Google Drive với cấu trúc sau:

```
MyDrive/
└── DeepFake_Dataset/
    ├── Deepfakes/
    │   ├── REAL/
    │   │   ├── video_1/
    │   │   │   ├── frame_001.jpg
    │   │   │   ├── frame_002.jpg
    │   │   │   └── ...
    │   │   └── video_2/
    │   └── FAKE/
    │       ├── video_1/
    │       └── video_2/
    ├── Face2Face/
    │   ├── REAL/
    │   └── FAKE/
    ├── FaceSwap/
    │   ├── REAL/
    │   └── FAKE/
    └── NeuralTextures/
        ├── REAL/
        └── FAKE/
```

### 1.2. Upload Dataset
**Cách 1: Qua Google Drive Web Interface**
1. Truy cập [Google Drive](https://drive.google.com)
2. Tạo folder `DeepFake_Dataset`
3. Upload các folder dataset vào

**Cách 2: Qua Google Drive Desktop**
1. Cài đặt Google Drive Desktop
2. Sync folder dataset lên Drive

**⚠️ Lưu ý**: Dataset có thể khá lớn (vài GB đến vài chục GB), hãy đảm bảo có đủ dung lượng Google Drive.

---

## 2. Setup Project

### 2.1. Upload Project lên Google Drive
Upload toàn bộ folder project lên Google Drive:

```
MyDrive/
└── DeepFake-Detection/
    ├── train_colab.ipynb
    ├── config_colab.py
    ├── requirements.txt
    ├── train.py
    ├── dataset/
    ├── network/
    └── utils/
```

### 2.2. Kiểm tra Files
Đảm bảo các files sau tồn tại:
- ✅ `train_colab.ipynb` - Notebook chính để train
- ✅ `config_colab.py` - Config cho Colab
- ✅ `requirements.txt` - Dependencies
- ✅ `train.py` - Training logic
- ✅ `dataset/dataset.py` - Dataset loader
- ✅ `network/` - Model architecture

---

## 3. Train trên Colab

### 3.1. Mở Notebook
1. Truy cập [Google Colab](https://colab.research.google.com)
2. **File** → **Upload notebook**
3. Chọn tab **Google Drive**
4. Navigate đến `DeepFake-Detection/train_colab.ipynb`
5. Click Open

### 3.2. Cấu hình Runtime
1. **Runtime** → **Change runtime type**
2. Chọn:
   - **Hardware accelerator**: GPU (T4, V100, hoặc A100 nếu có)
   - **Runtime shape**: High-RAM (nếu dataset lớn)
3. Click **Save**

### 3.3. Chạy Training
Chạy từng cell theo thứ tự:

#### Cell 1-2: Kiểm tra GPU & Mount Drive
```python
!nvidia-smi
from google.colab import drive
drive.mount('/content/drive')
```

#### Cell 3: Setup Project
Notebook sẽ tự động copy project từ Drive vào `/content/`

#### Cell 4-6: Cài đặt Dependencies
- Cài đặt CMake, dlib
- Install requirements
- Download shape predictor cho face detection

#### Cell 7: Kiểm tra Dataset
Verify cấu trúc dataset, đếm số lượng images

#### Cell 8-9: Training Config
Cấu hình hyperparameters, có thể tùy chỉnh:
```python
config['batch_size'] = 32  # Tăng nếu GPU mạnh
config['pretrain_epochs'] = 15
config['train_epochs'] = 25
```

#### Cell 10-12: Train Model
- Pretrain model
- Train model
- Auto-save checkpoints vào Google Drive

#### Cell 13: TensorBoard
Xem training metrics real-time

#### Cell 14: Test Model
Test model trên các datasets

### 3.4. Monitor Training
- Xem progress bars trong notebook
- Mở TensorBoard để xem graphs
- Logs được lưu vào Google Drive

---

## 4. Train trên VS Code với Colab

### 4.1. Cài đặt Extension
1. Mở VS Code
2. Install extension: **Jupyter**
3. Install extension: **Python**

### 4.2. Kết nối Google Colab
**Option 1: Sử dụng Colab Backend**
1. Mở `train_colab.ipynb` trong VS Code
2. Click **Select Kernel** → **Existing Jupyter Server**
3. Nhập URL của Colab runtime
4. Chạy cells như trên Colab

**Option 2: Local Jupyter với Colab Resources**
1. Install `jupyter-colab` extension
2. Authenticate với Google account
3. Select Colab runtime

### 4.3. Workflow trong VS Code
```bash
# 1. Mở project
code /path/to/DeepFake-Detection

# 2. Mở notebook
train_colab.ipynb

# 3. Select Colab kernel

# 4. Run cells
Ctrl/Cmd + Enter để chạy từng cell
```

**Ưu điểm**:
- ✅ Edit code trong VS Code (tốt hơn Colab)
- ✅ Sử dụng GPU của Colab (miễn phí)
- ✅ IntelliSense, debugging
- ✅ Git integration

---

## 5. Troubleshooting

### ❌ Lỗi: "No module named 'dlib'"
```bash
# Chạy lại cell cài dlib
!apt-get update
!apt-get install -y cmake build-essential
!pip install cmake dlib
```

### ❌ Lỗi: "CUDA out of memory"
**Giải pháp**:
```python
# Giảm batch size
config['batch_size'] = 8  # hoặc 4

# Hoặc restart runtime và clear cache
import torch
torch.cuda.empty_cache()
```

### ❌ Lỗi: "shape_predictor_68_face_landmarks.dat not found"
Cell download shape predictor sẽ tự động tải file này. Nếu lỗi, chạy lại cell.

### ❌ Lỗi: "Dataset path not found"
Kiểm tra đường dẫn dataset:
```python
DATASET_PATH = '/content/drive/MyDrive/DeepFake_Dataset'

# Thay đổi nếu dataset ở vị trí khác
DATASET_PATH = '/content/drive/MyDrive/path/to/your/dataset'
```

### ❌ Colab Session Timeout
**Giải pháp**:
- Models và logs đã được lưu trên Google Drive
- Chạy lại notebook và training sẽ tiếp tục từ checkpoint
- Hoặc dùng script để giữ session alive:
```javascript
function ClickConnect(){
  console.log("Working"); 
  document.querySelector("colab-toolbar-button#connect").click() 
}
setInterval(ClickConnect, 60000)
```
Paste vào Console (F12) của browser.

### ❌ Lỗi Import modules
```python
# Thêm đường dẫn project vào sys.path
import sys
sys.path.insert(0, '/content/DeepFake-Detection')

# Hoặc thay đổi working directory
%cd /content/DeepFake-Detection
```

---

## 📊 Kết quả Training

### Models được lưu tại:
```
/content/drive/MyDrive/DeepFake_Models/
└── [save_name]/
    ├── pretrained_Build_Deepfakes_gsftmFalse_csmiamFalse_decamFalse_ratio0.7.pth
    └── best_Deepfakes_gsftmTrue_csmiamTrue_decamTrue.pth
```

### Logs được lưu tại:
```
/content/drive/MyDrive/DeepFake_Logs/
└── [save_name]/
    └── [các event files cho TensorBoard]
```

### Download Models về Local:
```python
from google.colab import files
files.download('/content/drive/MyDrive/DeepFake_Models/model.pth')
```

---

## 🎯 Tips & Best Practices

### 1. Tối ưu Training Time
- ✅ Sử dụng GPU runtime (T4 miễn phí)
- ✅ Tăng batch_size nếu GPU đủ RAM
- ✅ Giảm số epochs cho testing
- ✅ Sử dụng pretrained models

### 2. Quản lý Google Drive
- ✅ Tạo folders riêng cho từng experiment
- ✅ Đặt tên models theo format: `model_v1`, `model_v2`
- ✅ Backup logs định kỳ
- ✅ Xóa checkpoints cũ để tiết kiệm dung lượng

### 3. Monitor Training
- ✅ Mở TensorBoard ngay từ đầu
- ✅ Check loss curves thường xuyên
- ✅ Early stopping nếu overfitting
- ✅ Save best model theo AUC

### 4. Dataset Management
- ✅ Nén dataset thành .zip trước khi upload (nhanh hơn)
- ✅ Giải nén trên Colab nếu cần:
  ```python
  !unzip /content/drive/MyDrive/dataset.zip -d /content/data
  ```
- ✅ Sử dụng symbolic links nếu dataset quá lớn

### 5. Colab Pro Tips
- ✅ Colab Pro: GPU mạnh hơn, session dài hơn
- ✅ Colab Pro+: GPU A100, RAM 52GB
- ✅ Background execution: Đóng browser vẫn chạy
- ✅ TPU: Nhanh hơn GPU cho một số tasks

---

## 📞 Support

### Tài liệu tham khảo:
- [Google Colab Documentation](https://colab.research.google.com/notebooks/intro.ipynb)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [TensorBoard Guide](https://www.tensorflow.org/tensorboard/get_started)

### Issues:
Nếu gặp vấn đề, mở issue trên GitHub repository hoặc liên hệ qua email.

---

## 🎉 Kết luận

Bạn đã sẵn sàng train DeepFake Detection model trên Google Colab!

**Workflow tóm tắt**:
1. ✅ Upload dataset lên Google Drive
2. ✅ Upload project lên Google Drive
3. ✅ Mở `train_colab.ipynb` trên Colab
4. ✅ Chọn GPU runtime
5. ✅ Chạy từng cell theo thứ tự
6. ✅ Monitor với TensorBoard
7. ✅ Test model
8. ✅ Download kết quả

**Chúc bạn training thành công! 🚀**
