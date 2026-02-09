# config_colab.py
"""Cấu hình cho Google Colab với dataset từ Google Drive"""
import os


def get_colab_config(
        drive_dataset_path='/content/drive/MyDrive/DeepFake_Dataset',
        save_name="Deepfakes_colab",
        contrast_loss_weight=0.3,
        resume_training=False
):
    """
    Cấu hình cho training trên Google Colab
    
    Args:
        drive_dataset_path: Đường dẫn đến dataset trên Google Drive
        save_name: Tên để lưu model và logs
        contrast_loss_weight: Trọng số cho contrast loss
        resume_training: Nếu True, sẽ tiếp tục training từ checkpoint cuối cùng
    
    Returns:
        dict: Cấu hình training
    """
    
    # Kiểm tra xem có đang chạy trên Colab không
    try:
        from google.colab import drive
        is_colab = True
    except ImportError:
        is_colab = False
    
    # Đường dẫn dataset trên Google Drive
    pretrain_datasets = [
        f"{drive_dataset_path}/DeepFakes",
        f"{drive_dataset_path}/FaceShifter",
        f"{drive_dataset_path}/FaceSwap"
    ]
    
    train_datasets = [f"{drive_dataset_path}/DeepFakes"]
    
    val_datasets = [
        f"{drive_dataset_path}/FaceShifter",
        f"{drive_dataset_path}/FaceSwap"
    ]
    
    # Thư mục lưu model và logs (trên Colab hoặc local)
    if is_colab:
        # Lưu vào Google Drive để không mất khi session kết thúc
        model_save_dir = f'/content/drive/MyDrive/DeepFake_Models/{save_name}'
        log_dir = f'/content/drive/MyDrive/DeepFake_Logs/{save_name}'
        artifact_log_dir = f'/content/drive/MyDrive/DeepFake_Artifacts/{save_name}'
    else:
        model_save_dir = f'model/{save_name}'
        log_dir = f'./logs/{save_name}'
        artifact_log_dir = f'./artifact_logs/{save_name}'
    
    return {
        # Cấu hình dữ liệu
        'pretrain_datasets': pretrain_datasets,
        'train_datasets': train_datasets,
        'val_datasets': val_datasets,
        'save_name': save_name,
        'resize_size': (224, 224),
        'pretrain_real_ratio': 0.7,
        'hard_sample_ratio': 0.3,

        # Cấu hình mô hình
        'use_gsftm': True,
        'gsftm_high_freq_weight': 0.8,
        'use_csmiam': True,
        'use_decam': True,
        'decam_center_ratio': 0.7,
        'decam_high_freq_weight': 0.8,

        # Chiến lược huấn luyện
        'batch_size': 16,  # Có thể tăng nếu GPU Colab đủ mạnh
        'pretrain_epochs': 10,
        'train_epochs': 20,
        'pretrain_lr': 1.5e-4,
        'train_lr': 8e-6,
        'lr_scheduler': 'cosine',
        'contrast_loss_weight': contrast_loss_weight,
        'threshold_sample_ratio': 0.1,
        'threshold_percentile': 90,

        # Cấu hình đường dẫn lưu trữ
        'model_save_dir': model_save_dir,
        'log_dir': log_dir,
        'artifact_log_dir': artifact_log_dir,
        
        # Thông tin Google Drive
        'drive_dataset_path': drive_dataset_path,
        'is_colab': is_colab,
        
        # Resume training
        'resume_training': resume_training
    }


def setup_colab_environment():
    """
    Setup môi trường Google Colab
    - Mount Google Drive
    - Kiểm tra GPU
    - Cài đặt dependencies
    """
    import sys
    
    try:
        from google.colab import drive
        print("🔧 Đang mount Google Drive...")
        drive.mount('/content/drive')
        print("✅ Google Drive đã được mount thành công!")
        
        # Kiểm tra GPU
        import torch
        if torch.cuda.is_available():
            print(f"✅ GPU available: {torch.cuda.get_device_name(0)}")
            print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        else:
            print("⚠️ GPU không khả dụng! Hãy bật GPU trong Runtime > Change runtime type")
        
        return True
    except ImportError:
        print("⚠️ Không phải môi trường Google Colab")
        return False


def verify_dataset_structure(drive_dataset_path='/content/drive/MyDrive/DeepFake_Dataset'):
    """
    Kiểm tra cấu trúc dataset trên Google Drive
    
    Expected structure:
    drive_dataset_path/
    ├── DeepFakes/
    │   ├── REAL/
    │   └── FAKE/
    ├── FaceShifter/
    │   ├── REAL/
    │   └── FAKE/
    ├── FaceSwap/
    │   ├── REAL/
    │   └── FAKE/"""
    print(f"\n📂 Kiểm tra cấu trúc dataset tại: {drive_dataset_path}")
    
    if not os.path.exists(drive_dataset_path):
        print(f"❌ Không tìm thấy thư mục dataset: {drive_dataset_path}")
        print(f"   Hãy tạo thư mục và upload dataset lên Google Drive!")
        return False
    
    required_datasets = ['DeepFakes', 'FaceShifter', 'FaceSwap']
    missing_datasets = []
    
    for dataset in required_datasets:
        dataset_path = os.path.join(drive_dataset_path, dataset)
        if os.path.exists(dataset_path):
            # Kiểm tra thư mục REAL/FAKE
            real_path = os.path.join(dataset_path, 'REAL')
            fake_path = os.path.join(dataset_path, 'FAKE')
            
            real_exists = os.path.exists(real_path)
            fake_exists = os.path.exists(fake_path)
            
            if real_exists and fake_exists:
                # Đếm ảnh trong các folder con (video1, video2, ...)
                real_count = 0
                fake_count = 0
                
                # Đếm REAL
                print(f"   🔍 Đang đếm REAL images trong {dataset}...")
                real_subfolders = os.listdir(real_path)
                print(f"   📁 Tìm thấy {len(real_subfolders)} subfolders trong REAL/")
                
                for subfolder in real_subfolders:
                    subfolder_path = os.path.join(real_path, subfolder)
                    if os.path.isdir(subfolder_path):
                        try:
                            images = [f for f in os.listdir(subfolder_path) 
                                    if f.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp', '.gif'))]
                            if images:  # Chỉ count nếu có ảnh
                                real_count += len(images)
                                print(f"      ✓ {subfolder}: {len(images)} images")
                        except Exception as e:
                            print(f"      ✗ {subfolder}: Lỗi - {e}")
                            continue
                
                # Đếm FAKE
                print(f"   🔍 Đang đếm FAKE images trong {dataset}...")
                fake_subfolders = os.listdir(fake_path)
                print(f"   📁 Tìm thấy {len(fake_subfolders)} subfolders trong FAKE/")
                
                for subfolder in fake_subfolders:
                    subfolder_path = os.path.join(fake_path, subfolder)
                    if os.path.isdir(subfolder_path):
                        try:
                            images = [f for f in os.listdir(subfolder_path) 
                                    if f.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp', '.gif'))]
                            if images:  # Chỉ count nếu có ảnh
                                fake_count += len(images)
                                print(f"      ✓ {subfolder}: {len(images)} images")
                        except Exception as e:
                            print(f"      ✗ {subfolder}: Lỗi - {e}")
                            continue
                
                print(f"✅ {dataset}: {real_count} real, {fake_count} fake images")
            else:
                print(f"⚠️ {dataset}: Thiếu thư mục {'REAL' if not real_exists else 'FAKE'}")
                missing_datasets.append(dataset)
        else:
            print(f"❌ Không tìm thấy dataset: {dataset}")
            missing_datasets.append(dataset)
    
    if missing_datasets:
        print(f"\n⚠️ Một số dataset bị thiếu hoặc chưa đúng cấu trúc: {missing_datasets}")
        print("   Hãy upload dataset lên Google Drive với cấu trúc:")
        print("   dataset_name/REAL/ và dataset_name/FAKE/")
        return False
    
    print("\n✅ Tất cả dataset đã sẵn sàng!")
    return True