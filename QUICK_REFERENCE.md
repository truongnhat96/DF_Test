# 📝 Colab Training - Quick Reference Card

## 🚀 Quy trình nhanh (5 phút đầu)

```
1. Mở Colab: colab.research.google.com
2. Upload notebook: train_colab.ipynb
3. Runtime → GPU
4. Mount Drive (Cell 2)
5. Cài dependencies (Cell 4-5-6) → 5 phút
6. Kiểm tra environment (Cell sau Cell 6)
7. Verify dataset (Cell 7)
8. START TRAINING! (Cell 12)
```

---

## ⚠️ Lỗi thường gặp & Fix nhanh

| Lỗi | Cell nào | Fix |
|------|----------|-----|
| **No GPU** | Cell 1 | Runtime → Change → GPU |
| **Drive not mounted** | Cell 2 | Re-run Cell 2 |
| **ModuleNotFoundError** | Cell 10-11 | Runtime → Restart → Re-run từ Cell 2 |
| **Dataset not found** | Cell 7 | Check path: `DATASET_PATH` |
| **CUDA Out of Memory** | Cell 12-13 | `config['batch_size'] = 8` |
| **Import error** | Any | Restart Runtime → Skip Cell 4-5-6 |

---

## 📊 Cấu trúc Dataset CHÍNH XÁC

```
/content/drive/MyDrive/DeepFake_Dataset/
├── Deepfakes/
│   ├── REAL/          ← HOA, không phải real
│   │   └── video_*/
│   │       └── *.jpg
│   └── FAKE/          ← HOA, không phải fake
│       └── video_*/
├── Face2Face/
│   ├── REAL/
│   └── FAKE/
├── FaceSwap/
└── NeuralTextures/
```

**⚠️ Sai phổ biến:**
- ❌ `real` / `fake` (chữ thường)
- ❌ `Real` / `Fake` (chỉ viết hoa chữ đầu)
- ✅ `REAL` / `FAKE` (tất cả HOA)

---

## 🔧 Các lệnh hữu ích

### Kiểm tra GPU
```python
!nvidia-smi
```

### Kiểm tra Drive
```python
!ls /content/drive/MyDrive/
```

### Kiểm tra Dataset
```python
!ls /content/drive/MyDrive/DeepFake_Dataset/Deepfakes/
# Phải thấy: REAL  FAKE
```

### Check working directory
```python
!pwd
# Phải là: /content/DeepFake-Detection
```

### Restart Python kernel (không mất files)
```python
import os
os.kill(os.getpid(), 9)
```

### Clear GPU memory
```python
import torch
torch.cuda.empty_cache()
import gc
gc.collect()
```

---

## 📍 Thứ tự cells (ĐÚNG QUY TRÌNH)

1. ✅ Cell 1: Check GPU
2. ✅ Cell 2: Mount Drive  
   **→ Authorize Google account**
3. ✅ Cell 3: Copy project
4. ✅ Cell 4: Install dlib  
   **→ Đợi ~3 phút**
5. ✅ Cell 5: Install libraries  
   **→ Đợi ~2 phút**
6. ✅ Cell 6: Download shape predictor  
   **→ Đợi ~1 phút**
7. ✅ Cell sau 6: **Check environment**  
   **→ Tất cả phải PASS!**
8. ⚠️ **RESTART RUNTIME** (nếu cần)  
   **→ Runtime → Restart runtime**  
   **→ Chạy lại từ Cell 2**  
   **→ SKIP Cell 4-5-6**
9. ✅ Cell 7: Verify dataset
10. ✅ Cell 8-9: Config
11. ✅ Cell 10-11: Import modules
12. 🚀 Cell 12: **PRETRAIN**  
    **→ 30 phút - 2 giờ**
13. 🚀 Cell 13: **TRAIN**  
    **→ 1-3 giờ**
14. ✅ Cell 14: TensorBoard
15. ✅ Cell 15: Test
16. ✅ Cell 16: Download

---

## ⏱️ Thời gian ước tính

| Bước | Thời gian |
|------|-----------|
| Setup (Cell 1-6) | 5-10 phút |
| Verify (Cell 7-11) | 2-3 phút |
| Pretrain | 30 phút - 2 giờ |
| Train | 1-3 giờ |
| Test | 10-20 phút |
| **Tổng** | **~2-6 giờ** |

---

## 💾 Files được lưu ở đâu?

```
Google Drive/
├── DeepFake_Models/
│   └── Deepfakes_colab_v1/
│       ├── pretrained_*.pth
│       └── best_*.pth          ← Model tốt nhất
├── DeepFake_Logs/
│   └── Deepfakes_colab_v1/
│       └── events.out.tfevents.* ← TensorBoard
└── DeepFake_Artifacts/
```

**Lưu ý:** Tất cả tự động lưu trên Drive, không mất khi session timeout!

---

## 🎯 Config nhanh

### Training nhanh (test)
```python
config['pretrain_epochs'] = 2
config['train_epochs'] = 5
config['batch_size'] = 8
```

### Training đầy đủ (production)
```python
config['pretrain_epochs'] = 10
config['train_epochs'] = 20
config['batch_size'] = 16
```

### GPU yếu (Out of Memory)
```python
config['batch_size'] = 4
# hoặc
config['batch_size'] = 8
```

---

## 🔄 Session Timeout? Không sao!

**Nếu Colab disconnect:**
1. ✅ Models đã lưu trên Drive
2. ✅ Chạy lại notebook
3. ✅ Training tiếp từ checkpoint
4. ✅ Không mất dữ liệu

**Keep session alive:**
```javascript
// Paste vào Console (F12)
function ClickConnect(){
  console.log("Alive!"); 
  document.querySelector("colab-connect-button").click()
}
setInterval(ClickConnect, 60000)
```

---

## 📖 Tài liệu đầy đủ

- Chi tiết: [COLAB_WEB_GUIDE.md](COLAB_WEB_GUIDE.md)
- Quick start: [QUICK_START_COLAB.md](QUICK_START_COLAB.md)
- README: [README_COLAB.md](README_COLAB.md)

---

## 🆘 Cần giúp đỡ?

1. Check [COLAB_WEB_GUIDE.md](COLAB_WEB_GUIDE.md) section 4
2. Copy full error message
3. Screenshot
4. Mở issue trên GitHub

---

## ✅ Checklist trước khi train

- [ ] GPU enabled (Cell 1 có output)
- [ ] Drive mounted (Cell 2 có "Mounted at...")
- [ ] Project copied (Cell 3 có "✅ Project tìm thấy")
- [ ] Dependencies installed (Cell 4-5-6 xong)
- [ ] Environment checked (Cell sau 6: tất cả PASS)
- [ ] Dataset verified (Cell 7: "✅ Tất cả dataset sẵn sàng")
- [ ] Config đúng (Cell 8: check các giá trị)
- [ ] Imports OK (Cell 10-11: không có lỗi)

**→ Nếu tất cả ✅ → BẮT ĐẦU TRAINING!**

---

**Chúc bạn training thành công! 🚀**
