# check_environment.py
"""
Script kiểm tra môi trường Colab trước khi training
Giúp phát hiện lỗi sớm và đưa ra hướng dẫn sửa
"""

import sys
import os


def check_python_version():
    """Kiểm tra phiên bản Python"""
    print("🔍 Kiểm tra Python version...")
    version = sys.version_info
    if version.major == 3 and version.minor >= 8:
        print(f"   ✅ Python {version.major}.{version.minor}.{version.micro}")
        return True
    else:
        print(f"   ❌ Python {version.major}.{version.minor}.{version.micro}")
        print(f"   ⚠️ Yêu cầu Python >= 3.8")
        return False


def check_gpu():
    """Kiểm tra GPU"""
    print("\n🔍 Kiểm tra GPU...")
    try:
        import torch
        if torch.cuda.is_available():
            device_name = torch.cuda.get_device_name(0)
            memory = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"   ✅ GPU: {device_name}")
            print(f"   ✅ Memory: {memory:.2f} GB")
            return True
        else:
            print("   ❌ GPU không khả dụng!")
            print("   🔧 Giải pháp:")
            print("      1. Runtime → Change runtime type")
            print("      2. Hardware accelerator → GPU")
            print("      3. Save")
            return False
    except ImportError:
        print("   ❌ PyTorch chưa được cài đặt!")
        return False


def check_google_drive():
    """Kiểm tra Google Drive đã mount chưa"""
    print("\n🔍 Kiểm tra Google Drive...")
    drive_path = "/content/drive"
    if os.path.exists(drive_path) and os.path.ismount(drive_path):
        print(f"   ✅ Google Drive đã mount tại {drive_path}")
        return True
    else:
        print(f"   ❌ Google Drive chưa được mount!")
        print("   🔧 Giải pháp:")
        print("      from google.colab import drive")
        print("      drive.mount('/content/drive')")
        return False


def check_project_structure():
    """Kiểm tra cấu trúc project"""
    print("\n🔍 Kiểm tra cấu trúc project...")
    
    required_files = [
        'train.py',
        'config_colab.py',
        'dataset/dataset.py',
        'network/G2DMNet.py',
        'network/GSFTM.py',
        'network/CSMIAM.py',
        'network/DECAM.py',
        'utils/config.py'
    ]
    
    missing_files = []
    for file in required_files:
        if not os.path.exists(file):
            missing_files.append(file)
    
    if not missing_files:
        print(f"   ✅ Tất cả {len(required_files)} files cần thiết đều có")
        return True
    else:
        print(f"   ❌ Thiếu {len(missing_files)} files:")
        for file in missing_files:
            print(f"      - {file}")
        print("   🔧 Giải pháp:")
        print("      1. Kiểm tra lại Cell 3 (Copy project từ Drive)")
        print("      2. Đảm bảo project đã upload đầy đủ lên Drive")
        return False


def check_dataset(dataset_path='/content/drive/MyDrive/DeepFake_Dataset'):
    """Kiểm tra dataset"""
    print(f"\n🔍 Kiểm tra dataset tại {dataset_path}...")
    
    if not os.path.exists(dataset_path):
        print(f"   ❌ Không tìm thấy dataset!")
        print("   🔧 Giải pháp:")
        print(f"      1. Upload dataset lên Google Drive")
        print(f"      2. Đảm bảo path đúng: {dataset_path}")
        return False
    
    required_datasets = ['Deepfakes', 'Face2Face', 'FaceSwap', 'NeuralTextures']
    missing = []
    
    for dataset in required_datasets:
        dataset_dir = os.path.join(dataset_path, dataset)
        real_dir = os.path.join(dataset_dir, 'REAL')
        fake_dir = os.path.join(dataset_dir, 'FAKE')
        
        if not os.path.exists(dataset_dir):
            missing.append(dataset)
        elif not os.path.exists(real_dir) or not os.path.exists(fake_dir):
            print(f"   ⚠️ {dataset}: Thiếu folder REAL hoặc FAKE")
            missing.append(dataset)
    
    if missing:
        print(f"   ❌ Thiếu hoặc sai cấu trúc: {missing}")
        print("   🔧 Giải pháp:")
        print("      Cấu trúc yêu cầu:")
        print("      DeepFake_Dataset/")
        print("      ├── Deepfakes/")
        print("      │   ├── REAL/  ← Phải viết HOA")
        print("      │   └── FAKE/  ← Phải viết HOA")
        print("      └── ...")
        return False
    else:
        print(f"   ✅ Tất cả {len(required_datasets)} datasets đều có")
        return True


def check_dependencies():
    """Kiểm tra các thư viện đã cài"""
    print("\n🔍 Kiểm tra dependencies...")
    
    required_packages = {
        'torch': 'PyTorch',
        'torchvision': 'TorchVision',
        'PIL': 'Pillow',
        'cv2': 'OpenCV',
        'sklearn': 'Scikit-learn',
        'numpy': 'NumPy',
        'dlib': 'dlib',
        'tqdm': 'tqdm',
        'tensorboard': 'TensorBoard'
    }
    
    missing = []
    for package, name in required_packages.items():
        try:
            __import__(package)
            print(f"   ✅ {name}")
        except ImportError:
            print(f"   ❌ {name}")
            missing.append(name)
    
    if missing:
        print(f"\n   ⚠️ Thiếu {len(missing)} packages: {missing}")
        print("   🔧 Giải pháp:")
        print("      Chạy lại Cell 4-5 (Cài đặt dependencies)")
        print("      Sau đó: Runtime → Restart runtime")
        return False
    else:
        print(f"   ✅ Tất cả {len(required_packages)} packages đều có")
        return True


def check_shape_predictor():
    """Kiểm tra shape predictor file"""
    print("\n🔍 Kiểm tra shape predictor...")
    
    predictor_file = "shape_predictor_68_face_landmarks.dat"
    if os.path.exists(predictor_file):
        size_mb = os.path.getsize(predictor_file) / 1024 / 1024
        print(f"   ✅ {predictor_file} ({size_mb:.1f} MB)")
        return True
    else:
        print(f"   ❌ Không tìm thấy {predictor_file}")
        print("   🔧 Giải pháp:")
        print("      Chạy lại Cell 6 (Download shape predictor)")
        return False


def check_disk_space():
    """Kiểm tra dung lượng disk"""
    print("\n🔍 Kiểm tra dung lượng disk...")
    
    try:
        stat = os.statvfs('/content')
        free_gb = (stat.f_bavail * stat.f_frsize) / 1024 / 1024 / 1024
        total_gb = (stat.f_blocks * stat.f_frsize) / 1024 / 1024 / 1024
        used_gb = total_gb - free_gb
        
        print(f"   ✅ Total: {total_gb:.1f} GB")
        print(f"   ✅ Used: {used_gb:.1f} GB")
        print(f"   ✅ Free: {free_gb:.1f} GB")
        
        if free_gb < 5:
            print("   ⚠️ Cảnh báo: Dung lượng còn lại < 5GB")
            print("      Có thể gặp lỗi khi training!")
            return False
        return True
    except Exception as e:
        print(f"   ⚠️ Không thể kiểm tra disk space: {e}")
        return True


def main():
    """Chạy tất cả các kiểm tra"""
    print("="*80)
    print("🔧 KIỂM TRA MÔI TRƯỜNG GOOGLE COLAB")
    print("="*80)
    
    checks = [
        ("Python Version", check_python_version),
        ("GPU", check_gpu),
        ("Google Drive", check_google_drive),
        ("Project Structure", check_project_structure),
        ("Dependencies", check_dependencies),
        ("Shape Predictor", check_shape_predictor),
        ("Disk Space", check_disk_space),
    ]
    
    results = {}
    for name, check_func in checks:
        try:
            results[name] = check_func()
        except Exception as e:
            print(f"\n   ❌ Lỗi khi kiểm tra: {e}")
            results[name] = False
    
    # Tổng kết
    print("\n" + "="*80)
    print("📊 KẾT QUẢ KIỂM TRA")
    print("="*80)
    
    passed = sum(results.values())
    total = len(results)
    
    for name, result in results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status:12} {name}")
    
    print("-"*80)
    print(f"Tổng: {passed}/{total} checks passed")
    
    if passed == total:
        print("\n🎉 MÔI TRƯỜNG ĐÃ SẴN SÀNG ĐỂ TRAINING!")
        print("   Bạn có thể chạy tiếp các cells training.")
        return True
    else:
        print("\n⚠️ MÔI TRƯỜNG CHƯA SẴN SÀNG!")
        print("   Vui lòng sửa các lỗi trên trước khi training.")
        print("   Xem chi tiết tại: COLAB_WEB_GUIDE.md")
        return False


if __name__ == "__main__":
    main()
