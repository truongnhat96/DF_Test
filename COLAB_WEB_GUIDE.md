# 🌐 Hướng dẫn chi tiết sử dụng Google Colab Web Interface

## 📌 Mục lục
1. [Chuẩn bị trước khi bắt đầu](#1-chuẩn-bị-trước-khi-bắt-đầu)
2. [Upload và cấu hình](#2-upload-và-cấu-hình)
3. [Chạy từng bước trên Colab](#3-chạy-từng-bước-trên-colab)
4. [Xử lý lỗi thường gặp](#4-xử-lý-lỗi-thường-gặp)
5. [Best Practices](#5-best-practices)

---

## 1. Chuẩn bị trước khi bắt đầu

### 1.1. Chuẩn bị Dataset trên Google Drive

**Cấu trúc CHÍNH XÁC** (quan trọng!):
```
MyDrive/
└── DeepFake_Dataset/
    ├── Deepfakes/
    │   ├── REAL/           ⚠️ Phải viết HOA
    │   │   ├── video_1/
    │   │   │   ├── 001.jpg
    │   │   │   └── 002.jpg
    │   │   └── video_2/
    │   └── FAKE/           ⚠️ Phải viết HOA
    │       └── video_1/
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

**⚠️ LƯU Ý QUAN TRỌNG:**
- Tên folder phải là **REAL** và **FAKE** (viết HOA), KHÔNG phải `real`, `fake`
- Mỗi folder REAL/FAKE chứa các subfolder (video_1, video_2,...)
- Mỗi subfolder chứa các file ảnh (.jpg, .png, .jpeg)

### 1.2. Upload Project lên Google Drive

**Cách 1: Upload thủ công**
1. Mở Google Drive: https://drive.google.com
2. Tạo folder tên: `DeepFake-Detection`
3. Upload các files sau vào folder:
   ```
   DeepFake-Detection/
   ├── train_colab.ipynb          ✅ Quan trọng
   ├── config_colab.py             ✅ Quan trọng
   ├── train.py                    ✅ Quan trọng
   ├── requirements.txt            ✅ Quan trọng
   ├── dataset/
   │   ├── __init__.py
   │   └── dataset.py              ✅ Quan trọng
   ├── network/
   │   ├── __init__.py
   │   ├── G2DMNet.py
   │   ├── GSFTM.py
   │   ├── CSMIAM.py
   │   └── DECAM.py
   └── utils/
       ├── __init__.py
       └── config.py
   ```

**Cách 2: Sử dụng script tự động**
```bash
# Trên máy local
python upload_to_drive.py
```

### 1.3. Kiểm tra checklist

- [ ] Dataset đã upload đúng cấu trúc (REAL/FAKE viết HOA)
- [ ] Project đã upload đầy đủ files
- [ ] Có tài khoản Google
- [ ] Internet ổn định (để upload/download)

---

## 2. Upload và cấu hình

### 2.1. Mở Google Colab

1. Truy cập: **https://colab.research.google.com**
2. Đăng nhập Google account

### 2.2. Upload Notebook

**Cách 1: Từ Google Drive**
1. Click **File** → **Open notebook**
2. Chọn tab **Google Drive**
3. Navigate đến: `MyDrive/DeepFake-Detection/train_colab.ipynb`
4. Click **Open**

**Cách 2: Upload trực tiếp**
1. Click **File** → **Upload notebook**
2. Chọn file `train_colab.ipynb` từ máy
3. Upload

### 2.3. Cấu hình Runtime (QUAN TRỌNG!)

1. Click **Runtime** → **Change runtime type**
2. Cấu hình như sau:
   ```
   Runtime type: Python 3
   Hardware accelerator: GPU  ⚠️ BẮT BUỘC chọn GPU
   GPU type: T4 (hoặc V100, A100 nếu có Colab Pro)
   Runtime shape: Standard (hoặc High-RAM nếu dataset lớn)
   ```
3. Click **Save**
4. Notebook sẽ restart

### 2.4. Verify GPU

Chạy cell này để kiểm tra:
```python
!nvidia-smi
```

Kết quả mong đợi:
```
+-----------------------------------------------------------------------------+
| NVIDIA-SMI 525.x.xx    Driver Version: 525.x.xx    CUDA Version: 12.0     |
|-------------------------------+----------------------+----------------------+
| GPU  Name        Persistence-M| Bus-Id        Disp.A | Volatile Uncorr. ECC |
| Fan  Temp  Perf  Pwr:Usage/Cap|         Memory-Usage | GPU-Util  Compute M. |
|===============================+======================+======================|
|   0  Tesla T4            Off  | 00000000:00:04.0 Off |                    0 |
| N/A   XX°C    P0    XX W / XX W |      0MiB / 15360MiB |      0%      Default |
+-------------------------------+----------------------+----------------------+
```

✅ Nếu thấy thông tin GPU → OK  
❌ Nếu báo lỗi → Quay lại bước 2.3 và chọn GPU

---

## 3. Chạy từng bước trên Colab

### 📍 Cell 1: Kiểm tra GPU
```python
# Kiểm tra GPU
!nvidia-smi
```
**Kết quả mong đợi:** Thông tin GPU hiển thị  
**Nếu lỗi:** Xem [4.1 Lỗi GPU](#41-lỗi-gpu-không-khả-dụng)

---

### 📍 Cell 2: Mount Google Drive
```python
# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')
```
**Kết quả mong đợi:**
1. Hiện popup yêu cầu đăng nhập Google
2. Chọn account và cho phép truy cập
3. Thấy: `Mounted at /content/drive`

**Nếu lỗi:** Xem [4.2 Lỗi Mount Drive](#42-lỗi-mount-google-drive)

---

### 📍 Cell 3: Copy Project từ Drive
```python
import os

PROJECT_PATH = '/content/drive/MyDrive/DeepFake-Detection'

if not os.path.exists(PROJECT_PATH):
    print("⚠️ Project chưa có trên Drive!")
    print("Hãy upload folder project lên Google Drive")
else:
    print(f"✅ Project tìm thấy tại: {PROJECT_PATH}")
    !cp -r {PROJECT_PATH} /content/DeepFake-Detection
    %cd /content/DeepFake-Detection
```

**Kết quả mong đợi:**
```
✅ Project tìm thấy tại: /content/drive/MyDrive/DeepFake-Detection
/content/DeepFake-Detection
```

**Nếu lỗi:** 
- Kiểm tra lại tên folder trên Drive
- Đảm bảo đã upload đúng vị trí

---

### 📍 Cell 4-5-6: Cài đặt Dependencies

**⚠️ QUAN TRỌNG: Chạy theo đúng thứ tự!**

#### Cell 4: Cài CMake và dlib
```python
!apt-get update -qq
!apt-get install -y cmake build-essential
!pip install cmake
!pip install dlib
```
**Thời gian:** ~3-5 phút  
**Kết quả mong đợi:** `Successfully installed dlib-19.24.0`

#### Cell 5: Cài các thư viện khác
```python
!pip install -q torch torchvision
!pip install -q scikit-learn tensorboard tqdm
!pip install -q Pillow opencv-python
```
**Thời gian:** ~2-3 phút

#### Cell 6: Download shape predictor
```python
import os
import urllib.request
import bz2

predictor_url = "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
predictor_bz2 = "shape_predictor_68_face_landmarks.dat.bz2"
predictor_dat = "shape_predictor_68_face_landmarks.dat"

if not os.path.exists(predictor_dat):
    print("Đang download shape predictor...")
    urllib.request.urlretrieve(predictor_url, predictor_bz2)
    print("Đang giải nén...")
    with bz2.BZ2File(predictor_bz2) as fr, open(predictor_dat, "wb") as fw:
        fw.write(fr.read())
    os.remove(predictor_bz2)
    print(f"✅ Shape predictor đã sẵn sàng")
else:
    print(f"✅ Shape predictor đã tồn tại")
```
**Thời gian:** ~1 phút  
**Kích thước file:** ~99MB

**Nếu lỗi:** Xem [4.3 Lỗi cài đặt thư viện](#43-lỗi-cài-đặt-thư-viện)

---

### 📍 Cell 7: Kiểm tra Dataset

```python
from config_colab import setup_colab_environment, verify_dataset_structure

# Setup environment
setup_colab_environment()

# Đường dẫn dataset (THAY ĐỔI NẾU CẦN)
DATASET_PATH = '/content/drive/MyDrive/DeepFake_Dataset'

# Kiểm tra cấu trúc
verify_dataset_structure(DATASET_PATH)
```

**Kết quả mong đợi:**
```
🔧 Đang mount Google Drive...
✅ Google Drive đã được mount thành công!
✅ GPU available: Tesla T4
   Memory: 15.00 GB

📂 Kiểm tra cấu trúc dataset tại: /content/drive/MyDrive/DeepFake_Dataset
✅ Deepfakes: 1000 real, 1000 fake images
✅ Face2Face: 800 real, 800 fake images
✅ FaceSwap: 600 real, 600 fake images
✅ NeuralTextures: 500 real, 500 fake images

✅ Tất cả dataset đã sẵn sàng!
```

**Nếu lỗi:** Xem [4.4 Lỗi Dataset](#44-lỗi-dataset-không-tìm-thấy)

---

### 📍 Cell 8-9: Cấu hình Training

```python
from config_colab import get_colab_config

config = get_colab_config(
    drive_dataset_path=DATASET_PATH,
    save_name="Deepfakes_colab_v1",
    contrast_loss_weight=0.3
)

# In config
print("\n📋 Training Configuration:")
for key, value in config.items():
    if isinstance(value, list) and len(str(value)) > 100:
        print(f"{key}: [list with {len(value)} items]")
    else:
        print(f"{key}: {value}")
```

**Có thể tùy chỉnh:**
```python
# Cell 9: Tùy chỉnh config
config['batch_size'] = 16          # Giảm nếu Out of Memory
config['pretrain_epochs'] = 5      # Giảm để test nhanh
config['train_epochs'] = 10
```

---

### 📍 Cell 10-11: Import Modules

```python
# Cell 10: Import libraries
import torch
from torch.optim import AdamW
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss, TripletMarginLoss
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, recall_score
from tqdm import tqdm
import os
import gc
import numpy as np

from dataset.dataset import DeepFakeDataset, get_pretrain_loader, get_train_loader, get_valid_loader, get_test_loader
from network.G2DMNet import G2DMNet
from network.DECAM import DECAM, calculate_tf_tp

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\n🔧 Device: {device}")
if torch.cuda.is_available():
    print(f"   GPU: {torch.cuda.get_device_name(0)}")
    print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
```

```python
# Cell 11: Import training functions
import sys
sys.path.insert(0, '/content/DeepFake-Detection')

from train import (
    setup_logger,
    evaluate_model,
    compute_contrast_loss,
    pretrain_model,
    train_model
)
```

**Nếu lỗi:** Xem [4.5 Lỗi Import](#45-lỗi-import-modules)

---

### 📍 Cell 12: Pretrain Model

```python
print("\n" + "="*80)
print("🚀 BẮT ĐẦU PRETRAIN MODEL")
print("="*80)

pretrain_model(config, device)

print("\n" + "="*80)
print("✅ HOÀN THÀNH PRETRAIN")
print("="*80)
```

**Thời gian:** 30 phút - 2 giờ (tùy dataset size)  
**Theo dõi:** 
- Loss giảm dần
- Accuracy tăng dần
- Progress bar hiển thị

**⚠️ Nếu session timeout:**
- Model đã được lưu tự động trên Drive
- Có thể tiếp tục training từ checkpoint

---

### 📍 Cell 13: Train Model

```python
print("\n" + "="*80)
print("🚀 BẮT ĐẦU TRAIN MODEL")
print("="*80)

train_model(config, device)

print("\n" + "="*80)
print("✅ HOÀN THÀNH TRAIN")
print("="*80)
```

**Thời gian:** 1-3 giờ

---

### 📍 Cell 14: TensorBoard

```python
%load_ext tensorboard
%tensorboard --logdir {config['log_dir']}
```

**Kết quả:** TensorBoard interface hiển thị trong notebook

---

### 📍 Cell 15: Test Model

Chạy để test model trên các datasets

---

### 📍 Cell 16: Download Models

```python
from google.colab import files
import shutil

model_dir = config['model_save_dir']
zip_name = f"{config['save_name']}_models"

print(f"📦 Đang zip models từ: {model_dir}")
shutil.make_archive(zip_name, 'zip', model_dir)

print(f"⬇️ Download {zip_name}.zip...")
files.download(f"{zip_name}.zip")
```

**Kết quả:** File .zip tự động download về máy

---

## 4. Xử lý lỗi thường gặp

### 4.1. Lỗi GPU không khả dụng

**Triệu chứng:**
```
RuntimeError: CUDA out of memory
hoặc
No GPU available
```

**Giải pháp:**

1. **Kiểm tra Runtime:**
   - Runtime → Change runtime type → GPU

2. **Restart Runtime:**
   - Runtime → Restart runtime

3. **Giảm batch size:**
   ```python
   config['batch_size'] = 8  # hoặc 4
   ```

4. **Clear cache:**
   ```python
   import torch
   torch.cuda.empty_cache()
   import gc
   gc.collect()
   ```

### 4.2. Lỗi Mount Google Drive

**Triệu chứng:**
```
Mounted at /content/drive
NHƯNG không thấy files
```

**Giải pháp:**

1. **Kiểm tra path:**
   ```python
   !ls /content/drive/MyDrive/
   ```

2. **Re-mount:**
   ```python
   from google.colab import drive
   drive.flush_and_unmount()
   drive.mount('/content/drive', force_remount=True)
   ```

3. **Kiểm tra quyền truy cập:**
   - Đảm bảo đã cho phép Colab truy cập Drive

### 4.3. Lỗi cài đặt thư viện

**Triệu chứng:**
```
ERROR: Could not find a version that satisfies the requirement...
```

**Giải pháp:**

1. **Cài từng thư viện riêng lẻ:**
   ```python
   !pip install torch==2.0.0
   !pip install torchvision==0.15.0
   !pip install dlib==19.24.0
   ```

2. **Upgrade pip:**
   ```python
   !pip install --upgrade pip
   ```

3. **Clear pip cache:**
   ```python
   !pip cache purge
   ```

4. **Restart runtime sau khi cài:**
   - Runtime → Restart runtime
   - Chạy lại các cells

### 4.4. Lỗi Dataset không tìm thấy

**Triệu chứng:**
```
ValueError: Thư mục dữ liệu không tồn tại: .../REAL
```

**Giải pháp:**

1. **Kiểm tra cấu trúc folder:**
   ```python
   !ls /content/drive/MyDrive/DeepFake_Dataset/Deepfakes/
   ```
   
   Phải thấy: `REAL  FAKE` (viết HOA)

2. **Sửa tên folder nếu sai:**
   ```python
   # Rename real → REAL
   !mv /content/drive/MyDrive/DeepFake_Dataset/Deepfakes/real \
       /content/drive/MyDrive/DeepFake_Dataset/Deepfakes/REAL
   ```

3. **Thay đổi dataset path:**
   ```python
   DATASET_PATH = '/content/drive/MyDrive/YourActualPath'
   ```

### 4.5. Lỗi Import modules

**Triệu chứng:**
```
ModuleNotFoundError: No module named 'dataset'
```

**Giải pháp:**

1. **Kiểm tra working directory:**
   ```python
   !pwd
   # Phải là: /content/DeepFake-Detection
   ```

2. **Change directory:**
   ```python
   %cd /content/DeepFake-Detection
   ```

3. **Thêm vào sys.path:**
   ```python
   import sys
   sys.path.insert(0, '/content/DeepFake-Detection')
   ```

4. **Kiểm tra __init__.py:**
   ```python
   !ls dataset/
   # Phải có: __init__.py
   ```

### 4.6. Lỗi dlib shape predictor

**Triệu chứng:**
```
FileNotFoundError: shape_predictor_68_face_landmarks.dat not found
```

**Giải pháp:**

1. **Download lại:**
   ```python
   !wget http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2
   !bzip2 -d shape_predictor_68_face_landmarks.dat.bz2
   ```

2. **Kiểm tra file:**
   ```python
   !ls -lh shape_predictor_68_face_landmarks.dat
   # Kích thước: ~99MB
   ```

### 4.7. Lỗi Session Timeout

**Triệu chứng:**
Colab disconnect sau vài giờ

**Giải pháp:**

1. **Keep session alive (JavaScript):**
   - Mở Console (F12)
   - Paste code:
   ```javascript
   function ClickConnect(){
     console.log("Keeping alive..."); 
     document.querySelector("colab-connect-button").click()
   }
   setInterval(ClickConnect, 60000)
   ```

2. **Sử dụng Colab Pro:**
   - Session dài hơn (24h)
   - Không bị timeout thường xuyên

3. **Save checkpoint thường xuyên:**
   - Models đã được auto-save trên Drive
   - Tiếp tục training từ checkpoint

---

## 5. Best Practices

### 5.1. Trước khi train

✅ **Checklist:**
- [ ] GPU đã được enable
- [ ] Drive đã được mount
- [ ] Dataset structure đúng (REAL/FAKE)
- [ ] Tất cả thư viện đã cài
- [ ] Shape predictor đã download
- [ ] Config đã được verify

### 5.2. Trong khi train

✅ **Nên làm:**
- Monitor loss curves trên TensorBoard
- Check GPU memory usage
- Save notebook thường xuyên (Ctrl+S)
- Theo dõi console output

❌ **Không nên:**
- Đóng browser tab (dùng Keep-alive script)
- Thay đổi config giữa chừng
- Chạy nhiều notebooks cùng lúc
- Upload/download files lớn song song

### 5.3. Sau khi train

✅ **Nên làm:**
- Download models về local
- Backup logs
- Clear GPU memory
- Disconnect runtime nếu không dùng

### 5.4. Tiết kiệm GPU quota

- Sử dụng `batch_size` nhỏ hơn khi test
- Giảm epochs khi thử nghiệm
- Disconnect runtime khi không dùng
- Sử dụng CPU runtime cho data preparation

---

## 6. Workflow hoàn chỉnh

```
1. Mở Colab → Enable GPU
2. Mount Drive
3. Copy project vào /content
4. Cài dependencies (đúng thứ tự!)
5. Verify dataset
6. Configure training
7. Pretrain model
8. Train model
9. Test model
10. Download results
11. Disconnect runtime
```

---

## 7. FAQ

**Q: Tôi có cần Colab Pro không?**  
A: Không bắt buộc, nhưng:
- Pro: GPU mạnh hơn (V100/A100), session dài hơn
- Free: T4 GPU, đủ để train

**Q: Dataset tôi rất lớn (>50GB), làm sao?**  
A: 
- Upload lên Drive (có thể mất vài giờ)
- Hoặc dùng Google Cloud Storage
- Hoặc giảm số lượng samples

**Q: Training bị gián đoạn, phải làm gì?**  
A: Models đã auto-save trên Drive, chạy lại cell training

**Q: Làm sao biết training đang chạy đúng?**  
A: 
- Loss giảm dần
- Accuracy tăng dần  
- Progress bar chạy
- GPU usage cao (~80-100%)

**Q: Có thể train nhiều models cùng lúc không?**  
A: Không, mỗi session Colab chỉ có 1 GPU

---

## 🎯 Kết luận

Bạn đã sẵn sàng train trên Colab! 

**Nhớ:**
1. ✅ GPU phải được enable
2. ✅ Dataset phải đúng cấu trúc (REAL/FAKE)
3. ✅ Cài thư viện đúng thứ tự
4. ✅ Models tự động lưu trên Drive

**Chúc bạn training thành công! 🚀**

---

**Liên hệ support:** Nếu gặp lỗi không nằm trong guide này, hãy:
1. Copy full error message
2. Screenshot
3. Mở issue trên GitHub hoặc liên hệ
