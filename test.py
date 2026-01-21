import os
import json
import torch
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, recall_score, confusion_matrix, \
    ConfusionMatrixDisplay
from dataset.dataset import get_test_loader  # Đảm bảo hàm này tồn tại trong dataset/dataset.py
from tqdm import tqdm
import matplotlib.pyplot as plt
from network.G2DMNet import G2DMNet
from utils.config import get_config


def evaluate(model, test_loader, device, dataset_name):
    """Đánh giá mô hình và lưu kết quả (phân theo tên bộ dữ liệu)"""
    model.eval()
    test_labels = []
    test_preds = []
    test_probs = []

    with torch.no_grad():
        # Xử lý trường hợp bộ tải dữ liệu trống
        if len(test_loader) == 0:
            print(f"Cảnh báo: Bộ dữ liệu kiểm tra {dataset_name} không có dữ liệu, bỏ qua đánh giá")
            return None

        for images, labels in tqdm(test_loader, desc=f'Testing {dataset_name}', unit='batch'):
            images, labels = images.to(device), labels.to(device)
            outputs, _ = model(images)
            test_labels.extend(labels.cpu().numpy())
            test_preds.extend(outputs.argmax(1).cpu().numpy())
            test_probs.extend(torch.softmax(outputs, dim=1)[:, 1].cpu().numpy())

    # Tính toán các chỉ số đánh giá (xử lý trường hợp chỉ có một loại duy nhất trong nhãn)
    try:
        auc = roc_auc_score(test_labels, test_probs) if len(set(test_labels)) > 1 else 0.0
        f1 = f1_score(test_labels, test_preds)
        acc = accuracy_score(test_labels, test_preds)
        recall = recall_score(test_labels, test_preds)
    except Exception as e:
        print(f"Tính toán chỉ số thất bại ({dataset_name}): {str(e)}")
        return None

    # In kết quả
    print(f"\n===== Kết quả đánh giá bộ dữ liệu {dataset_name} =====")
    print(f"Accuracy: {acc:.4f}")
    print(f"AUC: {auc:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")

    # Lưu ma trận nhầm lẫn
    os.makedirs('picture', exist_ok=True)
    try:
        cm = confusion_matrix(test_labels, test_preds)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Real', 'Fake'])
        disp.plot(cmap=plt.cm.Blues)
        plt.title(f'Confusion Matrix - {dataset_name}')
        plt.savefig(f'picture/{dataset_name}_confusion_matrix.png', bbox_inches='tight')
        plt.close()
    except Exception as e:
        print(f"Lưu ma trận nhầm lẫn thất bại ({dataset_name}): {str(e)}")

    return {
        'dataset': dataset_name,
        'accuracy': acc,
        'auc': auc,
        'recall': recall,
        'f1': f1
    }


def evaluate_multiple_datasets(test_datasets, model_save_name, device, train_datasets):
    """Đánh giá nhiều bộ dữ liệu kiểm tra (thêm tham số train_datasets để khớp đường dẫn mô hình)"""
    # Lấy cấu hình (giữ nguyên các tham số giống giai đoạn huấn luyện)
    config = get_config(
        pretrain_datasets=[],
        train_datasets=train_datasets,  # Truyền đường dẫn bộ dữ liệu huấn luyện để xây dựng đường dẫn
        val_datasets=[],
        save_name=model_save_name
    )

    # Xây dựng đường dẫn mô hình hoàn toàn giống giai đoạn huấn luyện
    # Sửa đổi chính: khớp định dạng tên file mô hình đã lưu trong hàm train_model
    train_dataset_basename = os.path.basename(train_datasets[0])  # Lấy tên cơ sở của bộ dữ liệu huấn luyện
    model_filename = (f"best_{train_dataset_basename}_gsftm{config['use_gsftm']}"
                      f"_csmiam{config['use_csmiam']}_decam{config['use_decam']}.pth")
    model_path = os.path.join(config['model_save_dir'], model_filename)
    batch_size = config['batch_size']
    resize_size = config['resize_size']

    print(f"\n=====================================")
    print(f"Bắt đầu đánh giá mô hình: {model_save_name}")
    print(f"Đường dẫn tải mô hình: {model_path}")
    print(f"Danh sách bộ dữ liệu kiểm tra: {[os.path.basename(p) for p in test_datasets]}")
    print(f"=====================================")

    # Kiểm tra file mô hình có tồn tại không
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"File mô hình không tồn tại: {model_path}, vui lòng kiểm tra lại đường dẫn")

    # Khởi tạo mô hình (giữ nguyên cấu hình giống giai đoạn huấn luyện)
    model = G2DMNet(
        num_classes=2,
        pretrain=False,
        use_gsftm=config['use_gsftm'],
        use_csmiam=config['use_csmiam'],
        use_decam=config['use_decam'],
    ).to(device)

    # Tải trọng số mô hình
    try:
        model.load_state_dict(torch.load(model_path, map_location=device,weights_only=True))
    except Exception as e:
        raise RuntimeError(f"Tải trọng số mô hình thất bại: {str(e)}")
    model.eval()

    # In số lượng tham số mô hình
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Số lượng tham số có thể huấn luyện của mô hình: {param_count:,}")

    # Đánh giá từng bộ dữ liệu kiểm tra
    all_results = []
    for test_path in test_datasets:
        if not os.path.exists(test_path):
            print(f"Cảnh báo: Đường dẫn bộ dữ liệu kiểm tra không tồn tại {test_path}, bỏ qua")
            continue

        dataset_name = os.path.basename(test_path)
        # Thống nhất tên tham số thành root_paths (phù hợp với hàm tải dữ liệu)
        test_loader = get_test_loader(
            root_paths=[test_path],  # Truyền dưới dạng danh sách, phù hợp với định nghĩa hàm
            batch_size=batch_size,
            resize_size=resize_size
        )
        result = evaluate(model, test_loader, device, dataset_name)
        if result is not None:
            all_results.append(result)

    # Tổng hợp và lưu kết quả
    if all_results:
        print("\n===== Tổng hợp kết quả tất cả bộ dữ liệu kiểm tra =====")
        for res in all_results:
            print(f"{res['dataset']}: "
                  f"Acc={res['accuracy']:.4f}, "
                  f"AUC={res['auc']:.4f}, "
                  f"Recall={res['recall']:.4f}, "
                  f"F1={res['f1']:.4f}")

        # Lưu kết quả vào file JSON
        os.makedirs('evaluation_results', exist_ok=True)
        with open(f"evaluation_results/{model_save_name}_results.json", 'w', encoding='utf-8') as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)
        print(f"\nKết quả đánh giá đã được lưu tại: evaluation_results/{model_save_name}_results.json")
    else:
        print("\nCảnh báo: Không thu được kết quả đánh giá hợp lệ nào")

    return all_results


if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Thiết bị sử dụng: {device}")

    # Đường dẫn bộ dữ liệu kiểm tra (có thể chỉnh sửa theo thực tế)
    test_datasets = [
        r"D:\NCKH\dataSet\Deepfakes",
        r"D:\NCKH\dataSet\Face2Face",
        r"D:\NCKH\dataSet\FaceSwap",
        r"D:\NCKH\dataSet\NeuralTextures"
        # Có thể thêm nhiều bộ dữ liệu kiểm tra hơn
    ]

    # Thay đổi quan trọng: Định nghĩa đường dẫn bộ dữ liệu huấn luyện giống với giai đoạn huấn luyện (dùng để khớp đường dẫn mô hình)
    train_datasets = [
        r"D:\NCKH\dataSet\Deepfakes"
    ]

    # Tên lưu mô hình (phải trùng với save_name khi huấn luyện)
    model_save_name = "Deepfakes_pretrain_multi"

    # Thực hiện đánh giá (truyền đường dẫn bộ dữ liệu huấn luyện)
    try:
        evaluate_multiple_datasets(
            test_datasets=test_datasets,
            model_save_name=model_save_name,
            device=device,
            train_datasets=train_datasets  # Truyền đường dẫn bộ dữ liệu huấn luyện để xây dựng đường dẫn mô hình
        )
        print("\nTất cả bộ dữ liệu đánh giá hoàn thành!")
    except Exception as e:
        print(f"Lỗi trong quá trình đánh giá: {str(e)}")

