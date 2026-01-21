# config.py
"""Các tệp tham số cấu hình huấn luyện giúp tăng cường khả năng học các đặc điểm giả phổ biến và khái quát hóa trên nhiều tập dữ liệu."""


def get_config(
        pretrain_datasets=None,
        train_datasets=None,
        val_datasets=None,
        save_name="Deepfakes",
        contrast_loss_weight=0.3
):
    """
    Thu thập các tham số cấu hình huấn luyện, tối ưu hóa khả năng khái quát hóa trên nhiều tập dữ liệu và tăng cường khả năng học các đặc trưng chung giả.
    """
    # Thư mục gốc dữ liệu cơ bản
    base_data_root = 'D:/NCKH/dataSet'

    # Khởi tạo đường dẫn mặc định nếu không được cung cấp
    if pretrain_datasets is None:
        pretrain_datasets = [
            f"{base_data_root}/Deepfakes",
            f"{base_data_root}/Face2Face",
            f"{base_data_root}/FaceSwap"
        ]
    if train_datasets is None:
        train_datasets = [f"{base_data_root}/Deepfakes"]
    if val_datasets is None:
        val_datasets = [
            f"{base_data_root}/Face2Face",
            f"{base_data_root}/FaceSwap",
            f"{base_data_root}/NeuralTextures"
        ]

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
        'batch_size': 16,
        'pretrain_epochs': 10,
        'train_epochs': 20,
        'pretrain_lr': 1.5e-4,
        'train_lr': 8e-6,
        'lr_scheduler': 'cosine',
        'contrast_loss_weight': contrast_loss_weight,
        'threshold_sample_ratio': 0.1,
        'threshold_percentile': 90,

        # Cấu hình đường dẫn lưu trữ
        'model_save_dir': f'model/{save_name}',
        'log_dir': f'./logs/{save_name}',
        'artifact_log_dir': f'./artifact_logs/{save_name}'
    }
