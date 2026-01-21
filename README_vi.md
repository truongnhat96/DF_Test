# 🎭 G2DMNet - DeepFake Detection System

> **Mô hình AI phát hiện Deepfake** sử dụng Gabor Dual-Domain Multi-scale Network

---

## 📚 TÀI LIỆU MỚI (ĐƯỢC TẠO TỰ ĐỘNG)

### 🎯 Bắt đầu nhanh
1. **[QUICK_START.md](QUICK_START.md)** - Hướng dẫn bắt đầu cho người mới
2. **[EXPERIMENT_CHEATSHEET.md](EXPERIMENT_CHEATSHEET.md)** - Bảng cheat sheet các file quan trọng

### 📖 Tài liệu chi tiết
3. **[ARCHITECTURE_DOCUMENTATION.md](ARCHITECTURE_DOCUMENTATION.md)** - Tài liệu kiến trúc đầy đủ
   - Giải thích từng module (GSFTM, CSMIAM, DECAM)
   - Sơ đồ kiến trúc
   - Kích thước tensor flow
   - Phân tích kỹ thuật

4. **[EXPERIMENT_GUIDE.md](EXPERIMENT_GUIDE.md)** - Hướng dẫn thực nghiệm
   - Ablation study (tắt từng module)
   - Baseline models comparison
   - Hyperparameter tuning
   - Visualization tools
   - Cross-dataset evaluation

### 🛠️ Scripts hỗ trợ
5. **experiments/run_ablation.py** - Tự động chạy ablation study
6. **models/baseline_models.py** - Các mô hình baseline (ResNet, EfficientNet, etc.)
7. **tools/visualize.py** - Công cụ visualization (feature maps, attention)

---

## 🏗️ KIẾN TRÚC MÔ HÌNH

```
Input (224×224×3)
    ↓
GSFTM (Gabor Spatial-Frequency) → Phân tích texture & tần số
    ↓
Multi-Scale Conv → Xử lý đa tỷ lệ
    ↓
CSMIAM (Channel-Spatial Attention) → Tập trung vùng quan trọng
    ↓
EfficientNet-B0 Backbone → Trích xuất đặc trưng
    ↓
DECAM (Dual Entropy Attention) → Phát hiện vùng bất thường
    ↓
Classifier → Real/Fake
```

**Tham số**: ~4.1M (nhẹ hơn ResNet-50: 25.5M)

---


## Yêu Cầu Hệ Thống

Để chạy dự án này, bạn cần cài đặt các thư viện sau:

- Python 3.9+
- PyTorch
- torchvision
- matplotlib
- scikit-learn
- Pillow (PIL)
- numpy
- opencv-python
- dlib
- pandas
- tqdm

Bạn có thể cài đặt các thư viện cần thiết bằng pip:

```bash
pip install torch torchvision matplotlib scikit-learn pillow numpy opencv-python
```

Bộ dữ liệu có thể được tải xuống từ các liên kết được cung cấp bên dưới:
1. FaceForensics++: https://github.com/ondyari/FaceForensics
2. Celeb-DF: https://www.kaggle.com/datasets/reubensuju/celeb-df-v2
3. DFDC (DeepFake Detection Challenge): https://www.kaggle.com/c/deepfake-detection-challenge
4. WildDeepfake: https://drive.google.com/drive/folders/1Cb_OqksBU3x7HFIo8EvDTigU6IjM7tmp 


## Chuẩn Bị Dữ Liệu

### Bước 1: Chuyển Đổi Video Thành Các Khung Hình
Trích xuất các khung hình từ video bằng cách sử dụng các script tiền xử lý. Đảm bảo loại bỏ các khung hình chứa khuôn mặt không đầy đủ, vùng không phải khuôn mặt (ví dụ: tay, quần áo) hoặc nội dung nền không liên quan để tập trung vào vùng khuôn mặt.

### Bước 2: Cấu Trúc Dữ Liệu

Tổ chức bộ dữ liệu của bạn theo cấu trúc sau:

```
video_dataset/
    dataset_name1/
        REAL/
            video1/
                frame1.jpg
                frame2.jpg
                ...
            video2/
                ...
        FAKE/
            video1/
                frame1.jpg
                frame2.jpg
                ...
            video2/
                ...
    dataset_name2/
        ... (cấu trúc tương tự dataset_name1)
```

### Bước 3: Chia Dữ Liệu Thành Tập Huấn Luyện, Tập Xác Thực và Tập Kiểm Tra

Cấu hình đường dẫn dữ liệu trong `utils/config.py`.

## Huấn Luyện và Kiểm Tra Mô Hình

### Huấn Luyện Mô Hình
Chạy script huấn luyện để bắt đầu quá trình huấn luyện và lưu mô hình tốt nhất (dựa trên AUC xác thực):

```bash
python train.py
```

Mô hình tốt nhất sẽ được lưu trong thư mục `./checkpoints` với tên được tạo dựa trên các bộ dữ liệu huấn luyện.

### Kiểm Tra Mô Hình
Đánh giá mô hình đã huấn luyện trên tập kiểm tra bằng cách sử dụng:

```bash
python test.py
```

Lệnh này sẽ xuất ra các chỉ số của tập kiểm tra bao gồm Độ Chính Xác (ACC) và AUC-ROC.
