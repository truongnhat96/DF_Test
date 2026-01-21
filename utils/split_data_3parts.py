import os
import csv
import random
from tqdm import tqdm  # thư viện hiển thị thanh tiến trình

# Đặt hạt giống ngẫu nhiên để đảm bảo tính tái lập
random.seed(42)

def get_image_paths(folder_paths):
    """
    Lấy tất cả đường dẫn ảnh trong danh sách thư mục được chỉ định, có hiển thị thanh tiến trình.

    Tham số:
        folder_paths (list): Danh sách các đường dẫn thư mục.

    Trả về:
        list: Danh sách chứa tất cả đường dẫn ảnh.
    """
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
    image_paths = []
    for folder in tqdm(folder_paths, desc="Collecting image paths"):
        for root, _, files in os.walk(folder):
            for file in files:
                if os.path.splitext(file)[1].lower() in image_extensions:
                    image_paths.append(os.path.join(root, file))
    return image_paths

def split_folders(input_paths, label, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1):
    """
    Chia ảnh trong nhiều đường dẫn theo tỷ lệ thành train, val, test, có hiển thị thanh tiến trình.                     

    Tham số:
        input_paths (list): Danh sách các đường dẫn, mỗi đường dẫn chứa các thư mục
        label (int): Nhãn dữ liệu (0 hoặc 1)
        train_ratio (float): Tỷ lệ tập huấn luyện
        val_ratio (float): Tỷ lệ tập xác thực
        test_ratio (float): Tỷ lệ tập kiểm tra

    Trả về:
        dict: Chứa các đường dẫn ảnh và nhãn được chia thành 'train', 'val', 'test'
    """
    all_images = get_image_paths(input_paths)
    random.shuffle(all_images)

    # Tính toán kích thước mỗi tập
    total_count = len(all_images)
    train_count = int(total_count * train_ratio)
    val_count = int(total_count * val_ratio)

    # Sử dụng tqdm để hiển thị tiến trình khi chia dữ liệu
    train_data = [
        {'path': image, 'label': label}
        for image in tqdm(all_images[:train_count], desc="Chia dữ liệu tập huấn luyện")
    ]
    val_data = [
        {'path': image, 'label': label}
        for image in tqdm(all_images[train_count:train_count + val_count], desc="Chia dữ liệu tập xác thực")
    ]
    test_data = [
        {'path': image, 'label': label}
        for image in tqdm(all_images[train_count + val_count:], desc="Chia dữ liệu tập kiểm tra")
    ]

    return {'train': train_data, 'val': val_data, 'test': test_data}

def merge_splits(splits):
    """
    Kết hợp nhiều kết quả chia dữ liệu để tạo ra phân chia train, val, test hoàn chỉnh.

    Tham số:
        splits (list): Danh sách các kết quả chia dữ liệu, mỗi phần tử là một dict chứa train, val, test

    Trả về:
        dict: Dữ liệu train, val, test đã được hợp nhất
    """
    merged_data = {'train': [], 'val': [], 'test': []}
    for split in splits:
        for key in ['train', 'val', 'test']:
            merged_data[key].extend(split[key])
    return merged_data

def save_split_csvs(merged_data, output_dir):
    """
    Lưu các phân chia dữ liệu đã hợp nhất thành train.csv, val.csv, test.csv, có hiển thị thanh tiến trình.

    Tham số:
        merged_data (dict): Dữ liệu chứa train, val, test
        output_dir (str): Thư mục lưu các file CSV
    """
    # Xáo trộn toàn bộ dữ liệu
    all_data = merged_data['train'] + merged_data['val'] + merged_data['test']
    random.shuffle(all_data)

    # Phân phối lại dữ liệu theo tỷ lệ ban đầu
    train_ratio = len(merged_data['train']) / len(all_data)
    val_ratio = len(merged_data['val']) / len(all_data)
    test_ratio = len(merged_data['test']) / len(all_data)

    train_count = int(len(all_data) * train_ratio)
    val_count = int(len(all_data) * val_ratio)

    shuffled_train_data = all_data[:train_count]
    shuffled_val_data = all_data[train_count:train_count + val_count]
    shuffled_test_data = all_data[train_count + val_count:]

    os.makedirs(output_dir, exist_ok=True)
    for split_name, data in zip(['train', 'val', 'test'], [shuffled_train_data, shuffled_val_data, shuffled_test_data]):
        output_path = os.path.join(output_dir, f'{split_name}.csv')
        with open(output_path, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=['label', 'path'])
            writer.writeheader()  # Ghi tiêu đề cột
            writer.writerows(data)  # Ghi dữ liệu
    print(f"Dữ liệu đã được lưu vào thư mục {output_dir}!")

if __name__ == '__main__':
    # Đường dẫn dữ liệu Fake
    fake_paths = [
        r"F:/STAR/dataSet/FaceForensics++/manipulated_sequences/Deepfakes/c23/images_256",
        "F:/STAR/dataSet/FaceForensics++/manipulated_sequences/Face2Face/c23/images_256",
        "F:/STAR/dataSet/FaceForensics++/manipulated_sequences/FaceSwap/c23/images_256",
        "F:/STAR/dataSet/FaceForensics++/manipulated_sequences/NeuralTextures/c23/images_256"
    ]
    # Đường dẫn dữ liệu Real
    real_path = [
        r"F:/STAR/dataSet/FaceForensics++/original_sequences/youtube/c23/images_256"
        ]

    # Thư mục đầu ra
    output_dir = r"/home/inspur/STAR/deepFakeImageResnet/data/FaceShifter"

    print("Bắt đầu quá trình chia dữ liệu...")

    # Chia dữ liệu Fake (nhãn 0)
    fake_split = split_folders(fake_paths, label=0)

    # Chia dữ liệu Real (nhãn 1)
    real_split = split_folders(real_path, label=1)

    # Kết hợp dữ liệu Fake và Real
    merged_splits = merge_splits([fake_split, real_split])

    # Lưu vào train.csv, val.csv, test.csv
    save_split_csvs(merged_splits, output_dir)

    print("Quá trình chia dữ liệu và tạo CSV hoàn tất!")