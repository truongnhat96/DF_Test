import os  # Sử dụng để thao tác với hệ thống tệp
import pandas as pd  # Sử dụng để tạo file CSV
from tqdm import tqdm  # Sử dụng để hiển thị thanh tiến trình

# Định nghĩa đường dẫn lưu file CSV đầu ra
output_path = r"/home/inspur/STAR/deepFakeImage/data/HFFD_256"

# Đảm bảo đường dẫn lưu tồn tại
os.makedirs(output_path, exist_ok=True)

# Định nghĩa hàm tạo file CSV
def generate_csv(data_type, folder_path):
    """
    Tạo file CSV cho tập dữ liệu được chỉ định
    :param data_type: Loại tập dữ liệu (ví dụ 'test', 'train', 'valid')
    :param folder_path: Đường dẫn đến thư mục của tập dữ liệu tương ứng
    """
    # Sử dụng để lưu trữ đường dẫn ảnh và nhãn
    data = []

    # Duyệt thư mục 'real'
    real_folder = os.path.join(folder_path, "real")
    if os.path.exists(real_folder):
        real_files = [f for f in os.listdir(real_folder) if f.endswith(('.png', '.jpg', '.jpeg'))]
        for file_name in tqdm(real_files, desc=f"Processing real in {data_type}", unit="file"):
            data.append({
                "label": 1,  # nhãn real là 1
                "path": os.path.join(real_folder, file_name)  # Nối đường dẫn ảnh
            })

    # Duyệt thư mục 'fake'
    fake_folder = os.path.join(folder_path, "fake")
    if os.path.exists(fake_folder):
        fake_files = [f for f in os.listdir(fake_folder) if f.endswith(('.png', '.jpg', '.jpeg'))]
        for file_name in tqdm(fake_files, desc=f"Processing fake in {data_type}", unit="file"):
            data.append({
                "label": 0,  # nhãn fake là 0
                "path": os.path.join(fake_folder, file_name)  # Nối đường dẫn ảnh
            })

    # Chuyển dữ liệu thành DataFrame
    df = pd.DataFrame(data)

    # Xáo trộn thứ tự dữ liệu
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # Lưu thành file CSV
    csv_file_path = os.path.join(output_path, f"{data_type}.csv")
    df.to_csv(csv_file_path, index=False)  # Không lưu chỉ mục
    print(f"{data_type}.csv đã được lưu tại {csv_file_path}")

if __name__ == '__main__':
    # Định nghĩa đường dẫn tập dữ liệu
    data_paths = {
        "test": r"/home/inspur/STAR/deepFakeImage/data/HFFD_256/test",
        "train": r"/home/inspur/STAR/deepFakeImage/data/HFFD_256/train",
        #"valid": r"/home/inspur/STAR/deepFakeImage/data/real-vs-fake/valid"
    }

    # Duyệt mỗi tập dữ liệu và tạo file CSV tương ứng
    for data_type, folder_path in data_paths.items():
        generate_csv(data_type, folder_path)
