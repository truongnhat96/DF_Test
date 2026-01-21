import os
import random
import csv
from tqdm import tqdm


def get_image_paths():
    fake_dir = r"F:/STAR/dataSet/WildDeepfake/fake_train"
    real_dir = r"F:/STAR/dataSet/WildDeepfake/real_train"
    data = []
    # Duyệt thư mục fake
    for root, dirs, files in tqdm(os.walk(fake_dir), desc="Xử lý ảnh fake"):
        for file in files:
            if file.endswith(('.jpg', '.png', '.jpeg')):
                path = os.path.join(root, file)
                data.append(("0", path))
    # Duyệt thư mục real
    for root, dirs, files in tqdm(os.walk(real_dir), desc="Xử lý ảnh real"):
        for file in files:
            if file.endswith(('.jpg', '.png', '.jpeg')):
                path = os.path.join(root, file)
                data.append(("1", path))
    return data


def main():
    # Lấy đường dẫn ảnh và nhãn
    data = get_image_paths()
    # Xáo trộn dữ liệu
    random.shuffle(data)
    # Chỉ định đường dẫn lưu file CSV
    csv_file_path = r"/home/inspur/STAR/deepFakeImageResnet/data/wild/train.csv"
    # Kiểm tra thư mục có tồn tại không, nếu không thì tạo mới
    directory = os.path.dirname(csv_file_path)
    if not os.path.exists(directory):
        os.makedirs(directory)
    # Ghi dữ liệu vào file CSV
    with open(csv_file_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['label', 'path'])
        for label, path in data:
            writer.writerow([label, path])


if __name__ == "__main__":
    main()