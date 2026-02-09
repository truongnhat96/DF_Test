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

# Mô hình tùy chỉnh và bộ dữ liệu
from dataset.dataset import DeepFakeDataset, get_pretrain_loader, get_train_loader, get_valid_loader, get_test_loader
from network.G2DMNet import G2DMNet
from network.DECAM import DECAM, calculate_tf_tp
from utils.config import get_config


# Hàm lưu checkpoint
def save_checkpoint(epoch, model, optimizer, scheduler, best_metric, checkpoint_path, config=None):
    """Lưu checkpoint bao gồm model state, optimizer state, scheduler state và epoch hiện tại"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_metric': best_metric,
    }
    if scheduler is not None:
        checkpoint['scheduler_state_dict'] = scheduler.state_dict()
    if config is not None:
        checkpoint['config'] = config
    
    torch.save(checkpoint, checkpoint_path)
    print(f"  💾 Đã lưu checkpoint epoch {epoch + 1} tại: {checkpoint_path}")


# Hàm load checkpoint
def load_checkpoint(checkpoint_path, model, optimizer=None, scheduler=None, device='cuda'):
    """Load checkpoint và trả về epoch đã train"""
    if not os.path.exists(checkpoint_path):
        return 0, 0.0
    
    print(f"📥 Đang load checkpoint từ: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    start_epoch = checkpoint['epoch'] + 1
    best_metric = checkpoint.get('best_metric', 0.0)
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    print(f"✅ Đã load checkpoint từ epoch {checkpoint['epoch'] + 1}, best_metric={best_metric:.4f}")
    return start_epoch, best_metric


# Thiết lập TensorBoard logger
def setup_logger(config, stage, suffix=""):
    log_name = f"{stage}_gsftm_{config['use_gsftm']}_csmiam_{config['use_csmiam']}"
    if stage == 'pretrain':
        dataset_tags = "_".join([os.path.basename(p) for p in config['pretrain_datasets'][:2]])
        log_name += f"_datasets_{dataset_tags}_ratio_{config['pretrain_real_ratio']}"
    if stage == 'train':
        log_name += f"_decam_{config['use_decam']}"
    if suffix:
        log_name += f"_{suffix}"

    log_path = os.path.join(config['log_dir'], log_name)
    os.makedirs(config['log_dir'], exist_ok=True)
    return SummaryWriter(log_dir=log_path)


# Hàm đánh giá mô hình chung
def evaluate_model(model, dataloader, device, desc="Đang đánh giá"):
    """Đánh giá hiệu suất mô hình, hỗ trợ tùy chỉnh mô tả thanh tiến trình qua tham số desc"""
    model.eval()
    all_labels = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        # Sử dụng tqdm để bao bọc dataloader, hiển thị tiến trình đánh giá
        for images, labels in tqdm(dataloader, desc=desc, unit="batch"):
            images, labels = images.to(device), labels.to(device)
            outputs, _ = model(images)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(outputs.argmax(1).cpu().numpy())
            all_probs.extend(torch.softmax(outputs, dim=1)[:, 1].cpu().numpy())

    metrics = {
        'accuracy': accuracy_score(all_labels, all_preds),
        'f1': f1_score(all_labels, all_preds),
        'recall': recall_score(all_labels, all_preds)
    }

    # Tránh lỗi khi chỉ có một loại nhãn trong AUC
    if len(set(all_labels)) > 1:
        metrics['auc'] = roc_auc_score(all_labels, all_probs)
    else:
        metrics['auc'] = 0.0

    return metrics, all_labels


# Tính toán mất mát đối chiếu để tăng cường tính phân biệt của đặc trưng
def compute_contrast_loss(features, labels, margin=0.5):
    """
    Tính toán mất mát ba ngôi, tăng cường tính phân biệt giữa đặc trưng thật và giả
    Sửa lỗi: Đảm bảo chiều của negative khớp với anchor/positive
    """
    # Đảm bảo có đủ mẫu dương và âm
    if len(torch.unique(labels)) < 2:
        return torch.tensor(0.0, device=features.device)
        
    triplet_loss = TripletMarginLoss(margin=margin)
    loss = 0.0
    count = 0
    
    # Xử lý các tensor đặc trưng 4D (B, C, H, W) thành các đặc trưng 2D (B, C)
    if features.dim() == 4:
        features = F.adaptive_avg_pool2d(features, (1, 1)).squeeze(-1).squeeze(-1)  # Kết quả: (B, C)
    
    # Xây dựng bộ ba: anchor (thật), positive (thật), negative (giả)
    real_indices = torch.where(labels == 0)[0]
    fake_indices = torch.where(labels == 1)[0]
    
    if len(real_indices) < 2 or len(fake_indices) < 1:
        return torch.tensor(0.0, device=features.device)
    
    # Chọn ngẫu nhiên một số bộ ba để tính mất mát
    num_triplets = min(16, len(real_indices) // 2)
    for i in range(num_triplets):
        # Chọn ngẫu nhiên anchor và positive (cùng loại)
        anchor_idx, positive_idx = torch.randperm(len(real_indices))[:2]
        anchor_idx = real_indices[anchor_idx]
        positive_idx = real_indices[positive_idx]
        
        # Chọn ngẫu nhiên negative (khác loại) - Sửa cách lấy chỉ số
        negative_idx = fake_indices[torch.randint(0, len(fake_indices), (1,))[0]]  # Lưu ý thêm [0] để loại bỏ chiều dư thừa
        
        # Trích xuất bộ ba và đảm bảo chiều khớp
        anchor = features[anchor_idx].unsqueeze(0)  # (1, C)
        positive = features[positive_idx].unsqueeze(0)  # (1, C)
        negative = features[negative_idx].unsqueeze(0)  # (1, C)  # Sửa lỗi
        
        # Ép chiều dư thừa (bảo hiểm kép)
        anchor = anchor.squeeze(1) if anchor.dim() == 3 else anchor
        positive = positive.squeeze(1) if positive.dim() == 3 else positive
        negative = negative.squeeze(1) if negative.dim() == 3 else negative
        
        # Kiểm tra kích thước
        if anchor.shape != positive.shape or anchor.shape != negative.shape:
            print(f"Sửa lỗi vẫn không khớp kích thước: anchor={anchor.shape}, positive={positive.shape}, negative={negative.shape}")
            continue
            
        loss += triplet_loss(anchor, positive, negative)
        count += 1
    
    return loss / count if count > 0 else torch.tensor(0.0, device=features.device)
    

# Giai đoạn 1: Tiền huấn luyện
def pretrain_model(config, device):
    model = G2DMNet(
        num_classes=2,
        pretrain=True,
        use_gsftm=False,
        use_csmiam=False,
        use_decam=False,
        gsftm_high_freq_weight=config['gsftm_high_freq_weight']
    ).to(device)

    train_loader = get_pretrain_loader(
        root_paths=config['pretrain_datasets'],
        batch_size=config['batch_size'],
        resize_size=config['resize_size'],
        real_ratio=config['pretrain_real_ratio'],
        hard_sample_ratio=config['hard_sample_ratio']
    )
    valid_loader = get_valid_loader(
        root_paths=config['val_datasets'],
        batch_size=config['batch_size'],
        resize_size=config['resize_size']
    )

    # Hàm mất mát và bộ tối ưu hóa
    criterion_cls = CrossEntropyLoss(weight=torch.tensor([1.0, 2.0], device=device))
    optimizer = AdamW(model.parameters(), lr=config['pretrain_lr'], weight_decay=1e-5)
    
    # Bộ điều chỉnh tốc độ học
    scheduler = None
    if config['lr_scheduler'] == 'cosine':
        scheduler = CosineAnnealingLR(optimizer, T_max=config['pretrain_epochs'], eta_min=1e-6)

    writer = setup_logger(config, stage='pretrain')
    os.makedirs(config['model_save_dir'], exist_ok=True)
    dataset_tags = "_".join([os.path.basename(p) for p in config['pretrain_datasets'][:2]])
    model_path = os.path.join(
        config['model_save_dir'],
        f"pretrained_{dataset_tags}_gsftm{'False'}_csmiam{'False'}_decam{'False'}_ratio{config['pretrain_real_ratio']}.pth"
    )
    
    # Checkpoint path
    checkpoint_path = os.path.join(
        config['model_save_dir'],
        f"checkpoint_pretrain_{dataset_tags}_latest.pth"
    )
    
    # Load checkpoint nếu có và resume_training=True
    start_epoch = 0
    best_val_auc = 0.0
    if config.get('resume_training', False) and os.path.exists(checkpoint_path):
        start_epoch, best_val_auc = load_checkpoint(
            checkpoint_path, model, optimizer, scheduler, device
        )
        print(f"🔄 Tiếp tục training từ epoch {start_epoch + 1}")
    else:
        print(f"\n===== Bắt đầu giai đoạn tiền huấn luyện (đa bộ dữ liệu: {[os.path.basename(p) for p in config['pretrain_datasets']]}) =====")
        print(
            f"Cấu hình: Tỷ lệ mẫu thật={config['pretrain_real_ratio']}, GSFTM={'False'}, "
            f"CSMIAM={'False'}, DECAM={'False'}, Trọng số mất mát={config['contrast_loss_weight']}"
        )

    for epoch in range(start_epoch, config['pretrain_epochs']):
        model.train()
        total_loss = 0.0
        total_cls_loss = 0.0
        total_contrast_loss = 0.0
        train_labels = []
        train_preds = []

        # Tiến trình huấn luyện với tqdm
        for images, labels in tqdm(
                train_loader,
                desc=f'Giai đoạn tiền huấn luyện Epoch [{epoch + 1}/{config["pretrain_epochs"]}]',
                unit='batch'
        ):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()

            outputs, features = model(images)  # (B, 2), (B, C)
            
            # Tính mất mát phân loại
            cls_loss = criterion_cls(outputs, labels)
            
            # Tính mất mát (tăng tính phân biệt của đặc trưng)
            contrast_loss = compute_contrast_loss(features, labels) if config['contrast_loss_weight'] > 0 else 0
            
            # Tổng mất mát
            loss = cls_loss + config['contrast_loss_weight'] * contrast_loss
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            total_cls_loss += cls_loss.item()
            if config['contrast_loss_weight'] > 0:
                total_contrast_loss += contrast_loss.item()
                
            train_labels.extend(labels.cpu().numpy())
            train_preds.extend(outputs.argmax(1).cpu().numpy())

        # Bộ điều chỉnh tốc độ học
        if scheduler is not None:
            scheduler.step()

        # Tính toán các chỉ số huấn luyện
        avg_loss = total_loss / len(train_loader)
        avg_cls_loss = total_cls_loss / len(train_loader)
        avg_contrast_loss = total_contrast_loss / len(train_loader) if config['contrast_loss_weight'] > 0 else 0
        train_acc = accuracy_score(train_labels, train_preds)
        real_ratio = sum(1 for l in train_labels if l == 0) / len(train_labels)

        # Thêm thanh tiến trình đánh giá cho tập xác thực
        val_metrics, _ = evaluate_model(
            model,
            valid_loader,
            device,
            desc=f"Giai đoạn tiền huấn luyện Epoch [{epoch + 1}/{config['pretrain_epochs']}] Đánh giá tập xác thực"
        )

        # In kết quả của epoch hiện tại
        print(f"Epoch [{epoch + 1}/{config['pretrain_epochs']}]")
        print(f"  Huấn luyện: Tổng mất mát={avg_loss:.4f}, Mất mát phân loại={avg_cls_loss:.4f}, "
              f"Mất mát đối={avg_contrast_loss:.4f}, Độ chính xác={train_acc:.4f}, Tỷ lệ mẫu thật={real_ratio:.2f}")
        print(f"  Xác thực: Độ chính xác={val_metrics['accuracy']:.4f}, AUC={val_metrics['auc']:.4f}")

        # Ghi vào nhật ký TensorBoard
        writer.add_scalar('Loss/total', avg_loss, epoch)
        writer.add_scalar('Loss/classification', avg_cls_loss, epoch)
        if config['contrast_loss_weight'] > 0:
            writer.add_scalar('Loss/contrast', avg_contrast_loss, epoch)
        writer.add_scalar('Accuracy/train', train_acc, epoch)
        writer.add_scalar('RealRatio/train', real_ratio, epoch)
        writer.add_scalar('Accuracy/val', val_metrics['accuracy'], epoch)
        writer.add_scalar('AUC/val', val_metrics['auc'], epoch)

        # Lưu checkpoint mỗi epoch
        save_checkpoint(
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            best_metric=best_val_auc,
            checkpoint_path=checkpoint_path,
            config=config
        )
        
        # Lưu mô hình tốt nhất dựa trên AUC tập xác thực
        if val_metrics['auc'] > best_val_auc:
            best_val_auc = val_metrics['auc']
            torch.save(model.state_dict(), model_path)
            print(f"  💫 Lưu mô hình tiền huấn luyện tốt nhất (AUC={best_val_auc:.4f})")
    writer.close()
    print(f"===== Kết thúc giai đoạn tiền huấn luyện =====")
    return model_path


# Giai đoạn 2: Tính ngưỡng DECAM
def calculate_decam_thresholds(config, pretrained_model_path, device):
    print(f"\n===== Bắt đầu tính ngưỡng DECAM =====")

    model = G2DMNet(
        num_classes=2,
        pretrain=False,
        use_gsftm=False,
        use_csmiam=False,
        use_decam=True,
        gsftm_high_freq_weight=config['gsftm_high_freq_weight']
    ).to(device)

    model.load_state_dict(
        torch.load(pretrained_model_path, map_location=device),
        strict=False
    )

    train_dataset = DeepFakeDataset(
        root_paths=config['pretrain_datasets'],
        mode='train',
        split='train',
        resize_size=config['resize_size'],
        pretrain_mode=True,
        real_ratio=config['pretrain_real_ratio']
    )

    # Tính ngưỡng DECAM
    T_f, T_p = calculate_tf_tp(
        model=model,
        train_dataset=train_dataset,
        sample_ratio=config['threshold_sample_ratio'],
        device=device,
        percentile=config['threshold_percentile'],
        focus_face_core=True  # Tập trung vào khu vực lõi khuôn mặt để tính ngưỡng
    )

    print(f"Tính được ngưỡng DECAM: T_f={T_f:.4f}, T_p={T_p:.4f}")
    print(f"===== Kết thúc tính ngưỡng =====")
    return T_f, T_p


# Giai đoạn 3: Huấn luyện chính thức
def train_model(config, pretrained_model_path, T_f, T_p, device):
    model = G2DMNet(
        num_classes=2,
        pretrain=False,
        use_gsftm=config['use_gsftm'],
        use_csmiam=config['use_csmiam'],
        use_decam=config['use_decam'],
        decam_Tf=T_f,
        decam_Tp=T_p,
        gsftm_high_freq_weight=config['gsftm_high_freq_weight']
    ).to(device)

    # Sửa lỗi: Tải trọng số mô hình tiền huấn luyện, bỏ qua các lớp không khớp (như scale_conv)
    pretrained_state = torch.load(pretrained_model_path, map_location=device, weights_only=True)
    model_state = model.state_dict()

    # Lọc các tham số có hình dạng không khớp (chủ yếu là các lớp scale_conv).
    filtered_state = {}
    for k, v in pretrained_state.items():
        # Bỏ qua các lớp scale_conv (kênh đầu vào của mô hình tiền huấn luyện và mô hình hiện tại khác nhau)
        if k.startswith('scale_conv.'):
            continue
        # Chỉ giữ các tham số có hình dạng khớp
        if k in model_state and model_state[k].shape == v.shape:
            filtered_state[k] = v

    # Cập nhật tham số mô hình với các tham số đã lọc
    model_state.update(filtered_state)
    model.load_state_dict(model_state)

    # Khởi tạo mô-đun DECAM (giữ nguyên) nếu được sử dụng
    if config['use_decam'] and hasattr(model, 'decam') and model.decam is not None:
        model.decam = DECAM(
            T_f=T_f,
            T_p=T_p,
            beta_init=1.0,
            high_freq_weight=config['decam_high_freq_weight'],
            center_ratio=config['decam_center_ratio']
        ).to(device)
        print(f"Khởi tạo mô-đun DECAM hoàn thành (Ngưỡng: T_f={T_f:.4f}, T_p={T_p:.4f}, Tỷ lệ khu vực lõi={config['decam_center_ratio']})")


    train_loader = get_train_loader(
        root_paths=config['train_datasets'],
        batch_size=config['batch_size'],
        resize_size=config['resize_size'],
        hard_sample_ratio=config['hard_sample_ratio']
    )
    valid_loader = get_valid_loader(
        root_paths=config['val_datasets'],
        batch_size=config['batch_size'],
        resize_size=config['resize_size']
    )

    # Hàm mất mát và bộ tối ưu hóa
    criterion_cls = CrossEntropyLoss(weight=torch.tensor([1.0, 2.0], device=device))
    optimizer = AdamW(model.parameters(), lr=config['train_lr'], weight_decay=1e-5)
    
    # Bộ điều chỉnh tốc độ học
    scheduler = None
    if config['lr_scheduler'] == 'cosine':
        scheduler = CosineAnnealingLR(optimizer, T_max=config['train_epochs'], eta_min=1e-7)

    writer = setup_logger(config, stage='train')
    os.makedirs(config['model_save_dir'], exist_ok=True)
    model_path = os.path.join(
        config['model_save_dir'],
        f"best_{os.path.basename(config['train_datasets'][0])}_gsftm{config['use_gsftm']}"
        f"_csmiam{config['use_csmiam']}_decam{config['use_decam']}.pth"
    )
    
    # Checkpoint path
    checkpoint_path = os.path.join(
        config['model_save_dir'],
        f"checkpoint_train_{os.path.basename(config['train_datasets'][0])}_latest.pth"
    )
    
    # Load checkpoint nếu có và resume_training=True
    start_epoch = 0
    best_auc = 0.0
    if config.get('resume_training', False) and os.path.exists(checkpoint_path):
        start_epoch, best_auc = load_checkpoint(
            checkpoint_path, model, optimizer, scheduler, device
        )
        print(f"🔄 Tiếp tục training từ epoch {start_epoch + 1}")
    else:
        print(f"\n===== Bắt đầu giai đoạn huấn luyện chính thức (Dữ liệu chính: {[os.path.basename(p) for p in config['train_datasets']]}) =====")
        print(f"Cấu hình: DECAM={config['use_decam']}, Học suất={config['train_lr']}, "
              f"Trọng số mất mát đối比={config['contrast_loss_weight']}")

    for epoch in range(start_epoch, config['train_epochs']):
        model.train()
        total_loss = 0.0
        total_cls_loss = 0.0
        total_contrast_loss = 0.0
        train_labels = []
        train_preds = []

        # Thanh tiến trình huấn luyện
        for images, labels in tqdm(
                train_loader,
                desc=f'Huấn luyện chính thức Epoch [{epoch + 1}/{config["train_epochs"]}]',
                unit='batch'
        ):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()

            outputs, features = model(images)  # (B, 2), (B, C)
            
            # Tính mất mát phân loại
            cls_loss = criterion_cls(outputs, labels)
            
            # Tính mất mát
            contrast_loss = compute_contrast_loss(features, labels) if config['contrast_loss_weight'] > 0 else 0
            
            # Tổng mất mát
            loss = cls_loss + config['contrast_loss_weight'] * contrast_loss
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            total_cls_loss += cls_loss.item()
            if config['contrast_loss_weight'] > 0:
                total_contrast_loss += contrast_loss.item()
                
            train_labels.extend(labels.cpu().numpy())
            train_preds.extend(outputs.argmax(1).cpu().numpy())

        # Lập kế hoạch tỷ lệ học
        if scheduler is not None:
            scheduler.step()

        # Tính toán các chỉ số huấn luyện
        avg_loss = total_loss / len(train_loader)
        avg_cls_loss = total_cls_loss / len(train_loader)
        avg_contrast_loss = total_contrast_loss / len(train_loader) if config['contrast_loss_weight'] > 0 else 0
        train_acc = accuracy_score(train_labels, train_preds)
        train_recall = recall_score(train_labels, train_preds)

        # Đánh giá xác thực (có thanh tiến trình)
        val_metrics, _ = evaluate_model(
            model,
            valid_loader,
            device,
            desc=f"Huấn luyện chính thức Epoch [{epoch + 1}/{config['train_epochs']}] Đánh giá tập xác thực"
        )

        # In kết quả epoch hiện tại
        print(f"Epoch [{epoch + 1}/{config['train_epochs']}]")
        print(f"Huấn luyện: Tổng mất mát={avg_loss:.4f}, Mất mát phân loại={avg_cls_loss:.4f}, "
              f"Mất mát={avg_contrast_loss:.4f}, Độ chính xác={train_acc:.4f}, Độ hồi quy={train_recall:.4f}")
        print(f"  Xác thực: Độ chính xác={val_metrics['accuracy']:.4f}, AUC={val_metrics['auc']:.4f}, "
              f"F1={val_metrics['f1']:.4f}, Độ hồi quy={val_metrics['recall']:.4f}")

        # Ghi vào nhật ký TensorBoard
        writer.add_scalar('Loss/total', avg_loss, epoch)
        writer.add_scalar('Loss/classification', avg_cls_loss, epoch)
        if config['contrast_loss_weight'] > 0:
            writer.add_scalar('Loss/contrast', avg_contrast_loss, epoch)
        writer.add_scalar('Accuracy/train', train_acc, epoch)
        writer.add_scalar('Recall/train', train_recall, epoch)
        writer.add_scalar('Accuracy/val', val_metrics['accuracy'], epoch)
        writer.add_scalar('AUC/val', val_metrics['auc'], epoch)
        writer.add_scalar('F1/val', val_metrics['f1'], epoch)
        writer.add_scalar('Recall/val', val_metrics['recall'], epoch)

        # Lưu checkpoint mỗi epoch
        save_checkpoint(
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            best_metric=best_auc,
            checkpoint_path=checkpoint_path,
            config=config
        )
        
        # Lưu mô hình tốt nhất
        if val_metrics['auc'] > best_auc:
            best_auc = val_metrics['auc']
            torch.save(model.state_dict(), model_path)
            print(f"  💫 Lưu mô hình tốt nhất (AUC={best_auc:.4f}, F1={val_metrics['f1']:.4f})")
            # Dọn dẹp bộ nhớ GPU
            torch.cuda.empty_cache()
            gc.collect()

    writer.close()
    print(f"===== Giai đoạn huấn luyện chính thức kết thúc =====")
    return model_path


# Hàm đánh giá mô hình (hỗ trợ nhiều tập kiểm tra)
def evaluate_trained_model(config, model_path, device):
    """Đánh giá mô hình đã được huấn luyện trên nhiều tập kiểm tra"""
    print(f"\n===== Bắt đầu đánh giá mô hình =====")
    
    # Tải mô hình
    model = G2DMNet(
        num_classes=2,
        pretrain=False,
        use_gsftm=config['use_gsftm'],
        use_csmiam=config['use_csmiam'],
        use_decam=config['use_decam'],
        gsftm_high_freq_weight=config['gsftm_high_freq_weight']
    ).to(device)
    
    model.load_state_dict(
        torch.load(model_path, map_location=device),
        strict=False
    )
    model.eval()
    
    # Đánh giá trên mỗi tập xác thực
    all_metrics = {}
    for dataset_path in config['val_datasets']:
        dataset_name = os.path.basename(dataset_path)
        print(f"\n----- Đánh giá tập dữ liệu: {dataset_name} -----")
        
        test_loader = get_test_loader(
            root_paths=[dataset_path],
            batch_size=config['batch_size'],
            resize_size=config['resize_size']
        )
        
        metrics, _ = evaluate_model(
            model,
            test_loader,
            device,
            desc=f"Đánh giá {dataset_name}"
        )
        
        all_metrics[dataset_name] = metrics
        
        # In kết quả đánh giá
        print(f"Độ chính xác: {metrics['accuracy']:.4f}")
        print(f"AUC: {metrics['auc']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"F1 Score: {metrics['f1']:.4f}")
    
    print(f"\n===== Đánh giá mô hình hoàn tất =====")
    return all_metrics


# Huấn luyện trên một tập dữ liệu duy nhất
def train_multiple_datasets(pretrain_datasets, train_datasets, val_datasets, save_name, device, contrast_loss_weight=0.3):
    config = get_config(
        pretrain_datasets=pretrain_datasets,
        train_datasets=train_datasets,
        val_datasets=val_datasets,
        save_name=save_name,
        contrast_loss_weight=contrast_loss_weight
    )

    print(f"\n\n=====================================")
    print(f"Model: {config['save_name']}")
    print(f"Dữ liệu tiền huấn luyện: {[os.path.basename(p) for p in config['pretrain_datasets']]}")
    print(f"Dữ liệu huấn luyện chính: {[os.path.basename(p) for p in config['train_datasets']]}")
    print(f"Dữ liệu xác thực: {[os.path.basename(p) for p in config['val_datasets']]}")
    print(f"=====================================")

    os.makedirs(config['model_save_dir'], exist_ok=True)
    os.makedirs(config['artifact_log_dir'], exist_ok=True)

    # # Thực hiện quy trình huấn luyện ba giai đoạn
    pretrained_path = pretrain_model(config, device)

    T_f, T_p = 7.1436, 0.6930
    if config['use_decam']:
        T_f, T_p = calculate_decam_thresholds(config, pretrained_path, device)

    best_model_path = train_model(config, pretrained_path, T_f, T_p, device)
    # Đánh giá mô hình sau khi huấn luyện xong

    evaluate_trained_model(config, best_model_path, device)

    print(f"\n{config['save_name']} Quy trình huấn luyện hoàn tất!")


if __name__ == '__main__':
    # Cấu hình thiết bị
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Sử dụng thiết bị: {device}")

    # Đảm bảo hiển thị tiếng Việt bình thường (nếu cần)
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Arial Unicode MS", "sans-serif"]

    # Đường dẫn tập dữ liệu (sửa theo thực tế)
    pretrain_datasets = [
        r"D:\NCKH\dataSet\Build",
        r"D:\NCKH\dataSet\Deepfakes",
        r"D:\NCKH\dataSet\Face2Face",
        r"D:\NCKH\dataSet\FaceSwap",
    ]
    train_datasets = [
        r"D:\NCKH\dataSet\Build",
    ]
    val_datasets = [
        r"D:\NCKH\dataSet\Build",
        r"D:\NCKH\dataSet\Deepfakes",
        r"D:\NCKH\dataSet\Face2Face",
        r"D:\NCKH\dataSet\FaceSwap",
        r"D:\NCKH\dataSet\NeuralTextures",
    ]

    # Khởi động huấn luyện
    train_multiple_datasets(
        pretrain_datasets=pretrain_datasets,
        train_datasets=train_datasets,
        val_datasets=val_datasets,
        save_name="Deepfakes_pretrain_multi",
        device=device,
        contrast_loss_weight=0.3
    )

    print("\nTất cả quy trình huấn luyện đã hoàn thành!")

# ========== COLAB WRAPPER FUNCTIONS ==========
# Các hàm wrapper đơn giản hóa cho Colab notebook

def run_pretrain(config, device):
    """
    Wrapper cho pretrain_model để dễ sử dụng trong Colab
    Tự động xử lý resume từ checkpoint nếu config['resume_training'] = True
    
    Returns:
        str: Đường dẫn đến pretrained model
    """
    return pretrain_model(config, device)


def run_train(config, device, pretrained_model_path=None):
    """
    Wrapper cho train_model để dễ sử dụng trong Colab
    Tự động tính DECAM thresholds và chạy training
    
    Args:
        config: Training config
        device: Device (cuda/cpu)
        pretrained_model_path: Đường dẫn đến pretrained model (nếu đã có)
    
    Returns:
        str: Đường dẫn đến best model
    """
    # Nếu chưa có pretrained model, chạy pretrain trước
    if pretrained_model_path is None:
        dataset_tags = "_".join([os.path.basename(p) for p in config['pretrain_datasets'][:2]])
        pretrained_model_path = os.path.join(
            config['model_save_dir'],
            f"pretrained_{dataset_tags}_gsftm{'False'}_csmiam{'False'}_decam{'False'}_ratio{config['pretrain_real_ratio']}.pth"
        )
        
        if not os.path.exists(pretrained_model_path):
            print("⚠️ Chưa có pretrained model. Vui lòng chạy pretrain trước!")
            return None
    
    # Tính DECAM thresholds
    T_f, T_p = 7.1436, 0.6930  # Default values
    if config['use_decam']:
        T_f, T_p = calculate_decam_thresholds(config, pretrained_model_path, device)
    
    # Chạy training
    best_model_path = train_model(config, pretrained_model_path, T_f, T_p, device)
    
    return best_model_path


def run_full_training(config, device):
    """
    Chạy toàn bộ quy trình: pretrain -> calculate thresholds -> train
    Wrapper cho train_multiple_datasets
    
    Args:
        config: Training config
        device: Device (cuda/cpu)
    
    Returns:
        str: Đường dẫn đến best model
    """
    os.makedirs(config['model_save_dir'], exist_ok=True)
    os.makedirs(config['artifact_log_dir'], exist_ok=True)
    
    # Pretrain
    pretrained_path = run_pretrain(config, device)
    
    # Train
    best_model_path = run_train(config, device, pretrained_path)
    
    # Evaluate
    if best_model_path and os.path.exists(best_model_path):
        evaluate_trained_model(config, best_model_path, device)
    
    return best_model_path