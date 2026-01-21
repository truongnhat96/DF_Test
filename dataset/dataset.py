# dataset.py
import os
import random
import torch
import numpy as np
from PIL import Image, ImageFilter, ImageDraw
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import dlib
from functools import partial

from torchvision.transforms import functional as F


# hàm tăng cường dữ liệu
def func_enhance_facial_regions(img, detector):
    """Tăng cường các vùng khuôn mặt chính như mắt, mũi, miệng để làm nổi bật các đặc điểm thực tế"""
    try:
        img_np = np.array(img)
        dets = detector(img_np, 1)
        if dets:
            face = dets[0]
            x1 = max(0, face.left() - 20)
            y1 = max(0, face.top() - 20)
            x2 = min(img.width, face.right() + 20)
            y2 = min(img.height, face.bottom() + 20)

            face_region = img.crop((x1, y1, x2, y2))
            enhanced_face = face_region.filter(ImageFilter.SHARPEN)
            enhanced_face = F.adjust_contrast(enhanced_face, 1.2)
            img.paste(enhanced_face, (x1, y1, x2, y2))
        else:
            # Nếu phát hiện khuôn mặt thất bại, tăng cường vùng trung tâm
            h, w = img.height, img.width
            x1, y1 = max(0, w//4), max(0, h//4)
            x2, y2 = min(w, 3*w//4), min(h, 3*h//4)
            face_region = img.crop((x1, y1, x2, y2))
            face_region = face_region.filter(ImageFilter.SHARPEN)
            img.paste(face_region, (x1, y1, x2, y2))
    except Exception as e:
        pass  # Bỏ qua lỗi tăng cường
    return img


def func_enhance_edges(img):
    """Tăng cường đặc điểm cạnh, làm nổi bật đường viền khuôn mặt thực tế"""
    edges = img.filter(ImageFilter.FIND_EDGES).convert('L')
    edges = edges.convert('RGB')
    return Image.blend(img, edges, alpha=0.15)


def func_enhance_real_texture(img, detector, predictor):
    """Tăng cường kết cấu tự nhiên của khuôn mặt thực (da, mống mắt, v.v.)"""
    try:
        img_np = np.array(img)
        dets = detector(img_np, 1)
        if dets:
            face = dets[0]
            shape = predictor(img_np, face)
            landmarks = [(p.x, p.y) for p in shape.parts()]

            # Tăng cường kết cấu da ở vùng má
            cheek_left = landmarks[1:4] + landmarks[31:34]
            cheek_right = landmarks[13:16] + landmarks[31:34]
            for cheek in [cheek_left, cheek_right]:
                x1 = min(p[0] for p in cheek) - 10
                y1 = min(p[1] for p in cheek) - 10
                x2 = max(p[0] for p in cheek) + 10
                y2 = max(p[1] for p in cheek) + 10

                cheek_region = img.crop((x1, y1, x2, y2))
                cheek_region = cheek_region.filter(ImageFilter.UnsharpMask(radius=1, percent=120))
                img.paste(cheek_region, (x1, y1, x2, y2))

            # Tăng cường kết cấu mắt
            left_eye = landmarks[36:42]
            right_eye = landmarks[42:48]
            for eye in [left_eye, right_eye]:
                x1 = min(p[0] for p in eye) - 3
                y1 = min(p[1] for p in eye) - 3
                x2 = max(p[0] for p in eye) + 3
                y2 = max(p[1] for p in eye) + 3

                eye_region = img.crop((x1, y1, x2, y2))
                eye_region = eye_region.filter(ImageFilter.SHARPEN)
                img.paste(eye_region, (x1, y1, x2, y2))
        else:
            # Tăng cường kết cấu vùng trung tâm nếu phát hiện khuôn mặt thất bại
            h, w = img.height, img.width
            x1, y1 = max(0, w//3), max(0, h//3)
            x2, y2 = min(w, 2*w//3), min(h, 2*h//3)
            region = img.crop((x1, y1, x2, y2))
            region = region.filter(ImageFilter.UnsharpMask(radius=1, percent=120))
            img.paste(region, (x1, y1, x2, y2))
    except Exception as e:
        pass
    return img


def func_simulate_universal_fake_artifacts(img, detector, predictor):
    """Mô phỏng các giả ảnh chung cho tất cả các loại giả mạo"""
    try:
        img_np = np.array(img)
        dets = detector(img_np, 1)
        if dets:
            face = dets[0]
            shape = predictor(img_np, face)
            landmarks = [(p.x, p.y) for p in shape.parts()]

            # Mô phỏng sự gián đoạn đường viền hàm (tất cả các loại giả mạo chung)
            if random.random() < 0.3:
                jawline = landmarks[0:17]
                draw = ImageDraw.Draw(img)
                for i in range(len(jawline) - 1):
                    if random.random() < 0.25:
                        offset = random.randint(-2, 2)
                        draw.line(
                            [(jawline[i][0] + offset, jawline[i][1] + offset),
                             (jawline[i + 1][0] + offset, jawline[i + 1][1] + offset)],
                            width=1,
                            fill=(255, 255, 255, 30)
                        )

            # Mô phỏng sự bất thường vùng mắt (tất cả các loại giả mạo chung)
            if random.random() < 0.3:
                left_eye = landmarks[36:42]
                right_eye = landmarks[42:48]
                for eye in [left_eye, right_eye]:
                    x1 = min(p[0] for p in eye) - 5
                    y1 = min(p[1] for p in eye) - 5
                    x2 = max(p[0] for p in eye) + 5
                    y2 = max(p[1] for p in eye) + 5

                    eye_region = img.crop((x1, y1, x2, y2))
                    if random.random() < 0.5:
                        eye_region = eye_region.filter(ImageFilter.GaussianBlur(radius=random.uniform(1, 1.8)))
                    else:
                        eye_region = F.adjust_hue(eye_region, random.uniform(-0.05, 0.05))
                    img.paste(eye_region, (x1, y1, x2, y2))
    except Exception as e:
        pass
    return img


def func_enhance_eye_mouth_regions(img, detector, predictor):
    """Tăng cường các chi tiết đặc trưng thực tế ở vùng mắt và miệng"""
    try:
        img_np = np.array(img)
        dets = detector(img_np, 1)
        if dets:
            face = dets[0]
            shape = predictor(img_np, face)
            landmarks = [(p.x, p.y) for p in shape.parts()]

            left_eye = landmarks[36:42]
            right_eye = landmarks[42:48]
            mouth = landmarks[48:68]

            for region in [left_eye, right_eye, mouth]:
                x1 = min(p[0] for p in region) - 3
                y1 = min(p[1] for p in region) - 3
                x2 = max(p[0] for p in region) + 3
                y2 = max(p[1] for p in region) + 3

                roi = img.crop((x1, y1, x2, y2))
                roi = F.adjust_contrast(roi, 1.1)
                roi = roi.filter(ImageFilter.SHARPEN)
                img.paste(roi, (x1, y1, x2, y2))
    except Exception as e:
        pass
    return img


def func_enhance_frequency_features(img, label):
    """Tăng cường đặc trưng miền tần số, làm nổi bật sự khác biệt giữa thật và giả"""
    try:
        img_np = np.array(img).astype(np.float32)
        img_np = img_np / 255.0
        
        # Thực hiện biến đổi Fourier trên mỗi kênh
        enhanced_channels = []
        for c in range(3):
            channel = img_np[:, :, c]
            
            # Biến đổi Fourier
            fft = np.fft.fft2(channel)
            fft_shift = np.fft.fftshift(fft)
            
            # Mặt nạ vùng tần số cao (trung tâm là tần số thấp, biên là tần số cao)
            h, w = channel.shape
            h_center, w_center = h // 2, w // 2
            mask = np.ones((h, w), dtype=np.float32)
            mask[h_center-15:h_center+15, w_center-15:w_center+15] = 0.7  # Giảm tần số thấp
            
            # Tăng cường kết cấu tần số cao cho mẫu thật, tăng cường nhiễu tần số cao cho mẫu giả
            if label == 0:  # Mẫu thật
                fft_shift *= (1 + 0.2 * mask)  # Tăng cường kết cấu tần số cao
            else:  # Mẫu giả
                fft_shift += 0.03 * np.random.randn(*fft_shift.shape) * mask  # Thêm nhiễu tần số cao
            
            # Biến đổi ngược trở lại miền không gian
            fft_inv = np.fft.ifftshift(fft_shift)
            channel_enhanced = np.fft.ifft2(fft_inv).real
            enhanced_channels.append(channel_enhanced)
        
        # Kết hợp các kênh và chuyển đổi về định dạng hình ảnh
        img_enhanced = np.stack(enhanced_channels, axis=2)
        img_enhanced = np.clip(img_enhanced * 255, 0, 255).astype(np.uint8)
        return Image.fromarray(img_enhanced)
    except Exception as e:
        return img


def clamp_image(x):
    """Giới hạn giá trị tensor hình ảnh trong khoảng [-5.0, 5.0] để tránh các giá trị ngoại lai sau chuẩn hóa"""
    return torch.clamp(x, min=-5.0, max=5.0)


# Lớp tập dữ liệu
class DeepFakeDataset(Dataset):
    def __init__(self,
                 root_paths,
                 mode='train',
                 split='train',
                 samples=None,
                 resize_size=(224, 224),
                 pretrain_mode=False,
                 real_ratio=0.7,
                 hard_sample_ratio=0.3):
        super(DeepFakeDataset, self).__init__()
        self.mode = mode
        self.split = split
        self.resize_size = resize_size
        self.root_paths = root_paths
        self.pretrain_mode = pretrain_mode
        self.real_ratio = real_ratio
        self.hard_sample_ratio = hard_sample_ratio

        # Đường dẫn mô hình dlib
        self.predictor_path = os.path.abspath("shape_predictor_68_face_landmarks.dat")
        self.detector = None  # Khởi tạo muộn
        self.predictor = None

        # Kiểm tra xem file dự đoán có tồn tại không
        if not os.path.exists(self.predictor_path):
            raise FileNotFoundError(f"Không tìm thấy file dự đoán dlib, vui lòng đảm bảo đường dẫn đúng: {self.predictor_path}")

        # Kiểm tra tất cả các thư mục dữ liệu
        required_folders = ['FAKE', 'REAL']
        for root_path in root_paths:
            for folder in required_folders:
                folder_path = os.path.join(root_path, folder)
                if not os.path.exists(folder_path):
                    raise ValueError(f"Thư mục dữ liệu không tồn tại: {folder_path}")

        # Tải tất cả các mẫu dữ liệu
        self.full_samples = []
        for root_path in root_paths:
            for label_str in ['REAL', 'FAKE']:
                label = 0 if label_str == 'REAL' else 1  # 0: Mẫu thật, 1: Mẫu giả
                label_folder = os.path.join(root_path, label_str)
                for subfolder in os.listdir(label_folder):
                    subfolder_path = os.path.join(label_folder, subfolder)
                    if not os.path.isdir(subfolder_path):
                        continue
                    # Thu thập các tệp hình ảnh trong thư mục con
                    image_files = [
                        os.path.join(subfolder_path, f)
                        for f in os.listdir(subfolder_path)
                        if f.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp', '.gif'))
                    ]
                    for img_file in image_files:
                        self.full_samples.append({
                            'image_path': img_file,
                            'label': label,
                            'source': root_path
                        })

        if not self.full_samples:
            raise ValueError(f"Không tìm thấy bất kỳ tệp hình ảnh nào trong {root_paths}")

        # Xử lý mẫu
        if samples is not None:
            self.samples = samples
        else:
            # Chế độ tiền huấn luyện: tỷ lệ mẫu thật cao
            if self.pretrain_mode and self.mode == 'train' and self.split == 'train':
                real_samples = [s for s in self.full_samples if s['label'] == 0]
                fake_samples = [s for s in self.full_samples if s['label'] == 1]

                if not real_samples or not fake_samples:
                    raise ValueError("Chế độ tiền huấn luyện yêu cầu cả mẫu thật và mẫu giả")

                # Tính số lượng mẫu theo tỷ lệ
                target_real = int(self.real_ratio * len(self.full_samples))
                target_fake = len(self.full_samples) - target_real

                # Lấy mẫu (ưu tiên đảm bảo đa dạng mẫu thật)
                selected_real = real_samples[:min(target_real, len(real_samples))]
                selected_fake = fake_samples[:min(target_fake, len(fake_samples))]

                # Bổ sung khi mẫu không đủ
                if len(selected_real) < target_real:
                    selected_real += random.choices(real_samples, k=target_real - len(selected_real))
                if len(selected_fake) < target_fake:
                    selected_fake += random.choices(fake_samples, k=target_fake - len(selected_fake))

                self.samples = selected_real + selected_fake
                random.shuffle(self.samples)

            # Chế độ huấn luyện thông thường: cân bằng mẫu nhưng giữ mẫu thật chiếm ưu thế
            else:
                if self.mode == 'train' and self.split == 'train':
                    real_samples = [s for s in self.full_samples if s['label'] == 0]
                    fake_samples = [s for s in self.full_samples if s['label'] == 1]
                    # Kiểm soát số lượng mẫu giả không vượt quá mẫu thật
                    target_fake_count = min(len(fake_samples), len(real_samples))
                    self.samples = real_samples + random.sample(fake_samples, target_fake_count)
                    random.shuffle(self.samples)

                # Phân chia tập huấn luyện và tập kiểm tra
                if self.mode == 'train':
                    train_samples, val_samples = train_test_split(
                        self.full_samples,
                        test_size=0.2,
                        random_state=42,
                        stratify=[s['label'] for s in self.full_samples]
                    )
                    self.samples = train_samples if self.split == 'train' else val_samples
                else:
                    self.samples = self.full_samples

        # Thêm thuộc tính labels (tăng tốc lọc mẫu thật)
        self.labels = [s['label'] for s in self.samples]

        # Khởi tạo hàm tăng cường (ràng buộc tham số)
        self.enhance_facial = partial(func_enhance_facial_regions, detector=self.detector)
        self.enhance_real_texture = partial(func_enhance_real_texture,
                                            detector=self.detector,
                                            predictor=self.predictor)
        self.simulate_artifact = partial(func_simulate_universal_fake_artifacts,
                                         detector=self.detector,
                                         predictor=self.predictor)
        self.enhance_eye_mouth = partial(func_enhance_eye_mouth_regions,
                                         detector=self.detector,
                                         predictor=self.predictor)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        # Khởi tạo mô hình dlib an toàn cho đa tiến trình
        if self.detector is None or self.predictor is None:
            try:
                # Mỗi tiến trình khởi tạo riêng để tránh xung đột đa tiến trình
                self.detector = dlib.get_frontal_face_detector()
                self.predictor = dlib.shape_predictor(self.predictor_path)
            except Exception as e:
                # Khởi tạo thất bại, tắt tăng cường (tránh sập chương trình)
                self.detector = None
                self.predictor = None
                print(f"Cảnh báo: khởi tạo mô hình dlib thất bại, tắt tăng cường khuôn mặt: {e}")

        sample = self.samples[idx]
        image_path = sample['image_path']
        label = sample['label']

        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            # Tải thất bại, sử dụng mẫu dự phòng ngẫu nhiên
            fallback_idx = random.randint(0, len(self.samples) - 1)
            fallback_sample = self.samples[fallback_idx]
            image = Image.open(fallback_sample['image_path']).convert('RGB')
            label = fallback_sample['label']
            print(f"Cảnh báo: tải hình ảnh {image_path} thất bại, sử dụng mẫu dự phòng: {fallback_sample['image_path']}")

        # Phân loại mẫu áp dụng tăng cường khác nhau
        if self.mode == 'train':
            # Mẫu thật: tăng cường đa dạng và chi tiết đặc trưng thật
            if label == 0:
                transform = transforms.Compose([
                    transforms.Resize((self.resize_size[0] + 32, self.resize_size[1] + 32)),
                    transforms.RandomCrop(self.resize_size),
                    transforms.RandomApply([transforms.Lambda(self.enhance_facial)], p=0.8),
                    transforms.RandomApply([transforms.Lambda(self.enhance_real_texture)], p=0.7),
                    transforms.RandomApply([transforms.Lambda(self.enhance_eye_mouth)], p=0.7),
                    transforms.RandomApply([transforms.Lambda(lambda x: func_enhance_frequency_features(x, label))], p=0.5),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomRotation(degrees=(-15, 15)),
                    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                    transforms.Lambda(clamp_image)
                ])

            # Mẫu giả: tăng cường các đặc điểm giả mạo phổ biến
            else:
                transform = transforms.Compose([
                    transforms.Resize((self.resize_size[0] + 32, self.resize_size[1] + 32)),
                    transforms.RandomCrop(self.resize_size),
                    transforms.RandomApply([transforms.Lambda(self.enhance_facial)], p=0.5),
                    transforms.RandomApply([transforms.Lambda(func_enhance_edges)], p=0.4),
                    transforms.RandomApply([transforms.Lambda(self.simulate_artifact)], p=0.3),
                    transforms.RandomApply([transforms.Lambda(lambda x: func_enhance_frequency_features(x, label))], p=0.5),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomRotation(degrees=(-10, 10)),
                    transforms.ColorJitter(brightness=0.15, contrast=0.15),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                    transforms.Lambda(clamp_image)
                ])
            image = transform(image)
        else:
            # Chế độ kiểm tra/đánh giá: chỉ xử lý cơ bản
            transform = transforms.Compose([
                transforms.Resize(self.resize_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            image = transform(image)

        return image, label


# Hàm tải dữ liệu
def get_pretrain_loader(root_paths,
                        batch_size,
                        resize_size=(224, 224),
                        real_ratio=0.7,
                        hard_sample_ratio=0.3):
    """Lấy bộ tải dữ liệu tiền huấn luyện (tỷ lệ mẫu thật cao)"""
    dataset = DeepFakeDataset(
        root_paths=root_paths,
        mode='train',
        split='train',
        resize_size=resize_size,
        pretrain_mode=True,
        real_ratio=real_ratio,
        hard_sample_ratio=hard_sample_ratio
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=8,
        pin_memory=True
    )


def get_train_loader(root_paths,
                     batch_size,
                     resize_size=(224, 224),
                     hard_sample_ratio=0.3):
    """Lấy bộ tải dữ liệu huấn luyện thông thường"""
    dataset = DeepFakeDataset(
        root_paths=root_paths,
        mode='train',
        split='train',
        resize_size=resize_size,
        pretrain_mode=False,
        hard_sample_ratio=hard_sample_ratio
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=8,
        pin_memory=True
    )


def get_valid_loader(root_paths,
                     batch_size,
                     resize_size=(224, 224)):
    """Lấy bộ tải dữ liệu kiểm tra"""
    full_dataset = DeepFakeDataset(
        root_paths=root_paths,
        mode='train',
        split='train',
        resize_size=resize_size
    )
    _, val_samples = train_test_split(
        full_dataset.samples,
        test_size=0.2,
        random_state=42,
        stratify=full_dataset.labels  # Dùng thuộc tính labels đã lưu để tăng tốc phân lớp mẫu
    )
    dataset = DeepFakeDataset(
        root_paths=root_paths,
        mode='train',
        split='val',
        samples=val_samples,
        resize_size=resize_size
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=8,
        pin_memory=True
    )


def get_test_loader(root_paths,
                    batch_size,
                    resize_size=(224, 224)):
    """Lấy bộ tải dữ liệu kiểm tra (hỗ trợ nhiều bộ kiểm tra)"""
    dataset = DeepFakeDataset(
        root_paths=root_paths,
        mode='test',
        resize_size=resize_size
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=8,
        pin_memory=True
    )


# Kiểm tra đơn vị
if __name__ == "__main__":
    try:
        # Kiểm tra bộ tải tiền huấn luyện (tỷ lệ mẫu thật cao)
        pretrain_loader = get_pretrain_loader(
            root_paths=[
                "F:/STAR/dataSet/DataSets_image/Deepfakes",
                "F:/STAR/dataSet/DataSets_image/Face2Face"
            ],
            batch_size=16,
            real_ratio=0.7
        )
        print(f"Số mẫu trong bộ dữ liệu tiền huấn luyện: {len(pretrain_loader.dataset)}")

        # Xác minh thuộc tính labels có hiệu lực
        dataset = pretrain_loader.dataset
        print(f"Độ dài thuộc tính labels: {len(dataset.labels)} (phải bằng số mẫu)")
        real_count = sum(1 for l in dataset.labels if l == 0)
        fake_count = len(dataset.labels) - real_count
        print(f"Tỷ lệ mẫu thật trong bộ dữ liệu tiền huấn luyện: {real_count / len(dataset.labels):.2f} (phải gần 0.7)")

        # Kiểm tra tải batch
        images, labels = next(iter(pretrain_loader))
        print(f"Hình dạng batch: Hình ảnh {images.shape}, Nhãn {labels.shape}")

        # Kiểm tra bộ tải kiểm tra (hỗ trợ nhiều đường dẫn)
        test_loader = get_test_loader(
            root_paths=["F:/STAR/dataSet/DataSets_image/Face2Face"],
            batch_size=8
        )
        print(f"Số mẫu trong bộ dữ liệu kiểm tra: {len(test_loader.dataset)}")

        print("Kiểm tra bộ dữ liệu thành công")
    except Exception as e:
        print(f"Kiểm tra bộ dữ liệu thất bại: {str(e)}")