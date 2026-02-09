"""
Script test trực quan với OpenCV cho DeepFake Detection
Hỗ trợ:
- Test với webcam real-time
- Test với video file
- Test với hình ảnh đơn lẻ
- Hiển thị kết quả trực quan với xác suất và nhãn
"""

import os
import cv2
import torch
import numpy as np
from torchvision import transforms
from network.G2DMNet import G2DMNet
from utils.config import get_config
import argparse


class DeepFakeDetector:
    def __init__(self, model_path, device='cuda'):
        """Khởi tạo detector"""
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"Đang sử dụng device: {self.device}")
        
        # Load model
        self.model = self._load_model(model_path)
        
        # Transform cho input
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
    def _load_model(self, model_path):
        """Load model từ file"""
        print(f"Đang tải model từ: {model_path}")
        
        # Tự động phát hiện cấu hình từ tên file
        filename = os.path.basename(model_path).lower()
        use_gsftm = 'gsftmtrue' in filename
        use_csmiam = 'csmiamtrue' in filename
        use_decam = 'decamtrue' in filename
        
        print(f"Cấu hình model phát hiện:")
        print(f"  - GSFTM: {use_gsftm}")
        print(f"  - CSMIAM: {use_csmiam}")
        print(f"  - DECAM: {use_decam}")
        
        # Khởi tạo model với cấu hình tự động
        model = G2DMNet(
            num_classes=2,
            image_size=(224, 224),
            pretrain=False,
            use_gsftm=use_gsftm,
            use_csmiam=use_csmiam,
            use_decam=use_decam
        ).to(self.device)
        
        # Load weights
        checkpoint = torch.load(model_path, map_location=self.device)
        model.load_state_dict(checkpoint)
        model.eval()
        
        print("✓ Model đã được tải thành công!")
        return model
    
    def predict(self, frame):
        """Dự đoán một frame"""
        # Preprocess
        img_tensor = self.transform(frame).unsqueeze(0).to(self.device)
        
        # Predict
        with torch.no_grad():
            outputs, _ = self.model(img_tensor)
            probs = torch.softmax(outputs, dim=1)
            pred_class = outputs.argmax(1).item()
            confidence = probs[0][pred_class].item()
        
        return pred_class, confidence, probs[0].cpu().numpy()
    
    def draw_result(self, frame, pred_class, confidence, probs):
        """Vẽ kết quả lên frame"""
        height, width = frame.shape[:2]
        
        # Xác định nhãn và màu sắc
        label = "FAKE" if pred_class == 1 else "REAL"
        color = (0, 0, 255) if pred_class == 1 else (0, 255, 0)  # Đỏ cho FAKE, Xanh cho REAL
        
        # Vẽ background cho text
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (width, 120), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
        
        # Vẽ nhãn chính
        font = cv2.FONT_HERSHEY_DUPLEX
        text = f"{label}: {confidence*100:.2f}%"
        cv2.putText(frame, text, (10, 50), font, 1.5, color, 3)
        
        # Vẽ xác suất chi tiết
        text_real = f"Real: {probs[0]*100:.2f}%"
        text_fake = f"Fake: {probs[1]*100:.2f}%"
        cv2.putText(frame, text_real, (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, text_fake, (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Vẽ thanh tiến trình confidence
        bar_width = int((width - 40) * confidence)
        cv2.rectangle(frame, (20, height - 30), (20 + bar_width, height - 10), color, -1)
        cv2.rectangle(frame, (20, height - 30), (width - 20, height - 10), (255, 255, 255), 2)
        
        return frame
    
    def test_webcam(self, camera_id=0):
        """Test với webcam real-time"""
        print("\n===== TEST VỚI WEBCAM =====")
        print("Nhấn 'q' để thoát")
        print("Nhấn 's' để lưu ảnh hiện tại")
        
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            print("Lỗi: Không thể mở webcam!")
            return
        
        # Set resolution
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Lỗi: Không đọc được frame!")
                break
            
            # Dự đoán
            pred_class, confidence, probs = self.predict(frame)
            
            # Vẽ kết quả
            result_frame = self.draw_result(frame, pred_class, confidence, probs)
            
            # Hiển thị FPS
            frame_count += 1
            cv2.putText(result_frame, f"Frame: {frame_count}", 
                       (result_frame.shape[1] - 200, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Hiển thị
            cv2.imshow('DeepFake Detection - Webcam', result_frame)
            
            # Xử lý phím
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                save_path = f'output_webcam_{frame_count}.jpg'
                cv2.imwrite(save_path, result_frame)
                print(f"✓ Đã lưu: {save_path}")
        
        cap.release()
        cv2.destroyAllWindows()
        print("\n✓ Đã đóng webcam")
    
    def test_video(self, video_path, save_output=False):
        """Test với video file"""
        print(f"\n===== TEST VỚI VIDEO =====")
        print(f"Video: {video_path}")
        print("Nhấn 'q' để thoát")
        print("Nhấn 'p' để pause/resume")
        
        if not os.path.exists(video_path):
            print(f"Lỗi: Không tìm thấy video: {video_path}")
            return
        
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print("Lỗi: Không thể mở video!")
            return
        
        # Lấy thông tin video
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"FPS: {fps}, Tổng frames: {total_frames}, Kích thước: {width}x{height}")
        
        # Writer cho output video
        out = None
        if save_output:
            output_path = video_path.replace('.', '_result.')
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            print(f"Sẽ lưu kết quả vào: {output_path}")
        
        frame_count = 0
        paused = False
        
        while True:
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    print("\n✓ Đã xử lý xong video")
                    break
                
                # Dự đoán
                pred_class, confidence, probs = self.predict(frame)
                
                # Vẽ kết quả
                result_frame = self.draw_result(frame, pred_class, confidence, probs)
                
                # Hiển thị tiến trình
                frame_count += 1
                progress = (frame_count / total_frames) * 100
                cv2.putText(result_frame, f"Frame: {frame_count}/{total_frames} ({progress:.1f}%)", 
                           (result_frame.shape[1] - 400, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                # Lưu frame nếu cần
                if save_output and out is not None:
                    out.write(result_frame)
                
                current_frame = result_frame
            
            # Hiển thị
            cv2.imshow('DeepFake Detection - Video', current_frame)
            
            # Xử lý phím
            key = cv2.waitKey(1 if not paused else 0) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('p'):
                paused = not paused
                print("⏸ Paused" if paused else "▶ Resumed")
        
        cap.release()
        if out is not None:
            out.release()
        cv2.destroyAllWindows()
    
    def test_image(self, image_path, save_output=True):
        """Test với hình ảnh đơn lẻ"""
        print(f"\n===== TEST VỚI HÌNH ẢNH =====")
        print(f"Image: {image_path}")
        
        if not os.path.exists(image_path):
            print(f"Lỗi: Không tìm thấy ảnh: {image_path}")
            return
        
        # Đọc ảnh
        frame = cv2.imread(image_path)
        if frame is None:
            print(f"Lỗi: Không thể đọc ảnh: {image_path}")
            return
        
        # Dự đoán
        pred_class, confidence, probs = self.predict(frame)
        
        # Vẽ kết quả
        result_frame = self.draw_result(frame, pred_class, confidence, probs)
        
        # In kết quả
        label = "FAKE" if pred_class == 1 else "REAL"
        print(f"\nKết quả: {label}")
        print(f"Độ tin cậy: {confidence*100:.2f}%")
        print(f"Xác suất Real: {probs[0]*100:.2f}%")
        print(f"Xác suất Fake: {probs[1]*100:.2f}%")
        
        # Lưu kết quả
        if save_output:
            output_path = image_path.replace('.', '_result.')
            cv2.imwrite(output_path, result_frame)
            print(f"\n✓ Đã lưu kết quả vào: {output_path}")
        
        # Hiển thị
        print("\nNhấn phím bất kỳ để đóng cửa sổ...")
        cv2.imshow('DeepFake Detection - Image', result_frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    def test_folder(self, folder_path, save_output=True):
        """Test với tất cả ảnh trong folder"""
        print(f"\n===== TEST VỚI FOLDER =====")
        print(f"Folder: {folder_path}")
        
        if not os.path.exists(folder_path):
            print(f"Lỗi: Không tìm thấy folder: {folder_path}")
            return
        
        # Lấy danh sách ảnh
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        images = [f for f in os.listdir(folder_path) 
                 if os.path.splitext(f)[1].lower() in image_extensions]
        
        if not images:
            print("Không tìm thấy ảnh nào trong folder!")
            return
        
        print(f"Tìm thấy {len(images)} ảnh")
        
        # Tạo folder output
        output_folder = os.path.join(folder_path, 'results')
        if save_output:
            os.makedirs(output_folder, exist_ok=True)
        
        results = []
        
        for i, img_name in enumerate(images, 1):
            img_path = os.path.join(folder_path, img_name)
            print(f"\n[{i}/{len(images)}] Đang xử lý: {img_name}")
            
            # Đọc và dự đoán
            frame = cv2.imread(img_path)
            if frame is None:
                print(f"⚠ Không thể đọc: {img_name}")
                continue
            
            pred_class, confidence, probs = self.predict(frame)
            label = "FAKE" if pred_class == 1 else "REAL"
            
            print(f"  Kết quả: {label} ({confidence*100:.2f}%)")
            
            results.append({
                'image': img_name,
                'label': label,
                'confidence': confidence,
                'real_prob': probs[0],
                'fake_prob': probs[1]
            })
            
            # Lưu kết quả
            if save_output:
                result_frame = self.draw_result(frame, pred_class, confidence, probs)
                output_path = os.path.join(output_folder, img_name)
                cv2.imwrite(output_path, result_frame)
        
        # Tổng kết
        print(f"\n{'='*50}")
        print(f"TỔNG KẾT:")
        print(f"  Tổng số ảnh: {len(results)}")
        print(f"  Real: {sum(1 for r in results if r['label'] == 'REAL')}")
        print(f"  Fake: {sum(1 for r in results if r['label'] == 'FAKE')}")
        if save_output:
            print(f"\n✓ Kết quả đã được lưu vào: {output_folder}")
        print(f"{'='*50}")


def main():
    parser = argparse.ArgumentParser(description='DeepFake Detection - Test trực quan với OpenCV')
    parser.add_argument('--model', type=str, required=True, help='Đường dẫn đến file model (.pth)')
    parser.add_argument('--mode', type=str, required=True, 
                       choices=['webcam', 'video', 'image', 'folder'],
                       help='Chế độ test: webcam, video, image, hoặc folder')
    parser.add_argument('--source', type=str, default='0', 
                       help='Nguồn đầu vào (camera id, đường dẫn video/image/folder)')
    parser.add_argument('--save', action='store_true', 
                       help='Lưu kết quả output')
    parser.add_argument('--device', type=str, default='cuda',
                       choices=['cuda', 'cpu'],
                       help='Device để chạy model')
    
    args = parser.parse_args()
    
    # Khởi tạo detector
    detector = DeepFakeDetector(args.model, device=args.device)
    
    # Chạy test theo mode
    if args.mode == 'webcam':
        camera_id = int(args.source) if args.source.isdigit() else 0
        detector.test_webcam(camera_id=camera_id)
    elif args.mode == 'video':
        detector.test_video(args.source, save_output=args.save)
    elif args.mode == 'image':
        detector.test_image(args.source, save_output=args.save)
    elif args.mode == 'folder':
        detector.test_folder(args.source, save_output=args.save)


if __name__ == '__main__':
    # Nếu chạy trực tiếp không có tham số, sử dụng mode interactive
    import sys
    if len(sys.argv) == 1:
        print("\n" + "="*70)
        print("       DEEPFAKE DETECTION - TEST TRỰC QUAN VỚI OPENCV")
        print("="*70)
        
        # Tự động tìm model
        model_dir = 'model/Deepfakes_pretrain_multi'
        model_files = [f for f in os.listdir(model_dir) if f.endswith('.pth')] if os.path.exists(model_dir) else []
        
        print("\n📁 Model có sẵn:")
        for i, mf in enumerate(model_files, 1):
            print(f"  {i}. {mf}")
        
        if model_files:
            choice = input(f"\nChọn model (1-{len(model_files)}) hoặc nhập đường dẫn: ").strip()
            if choice.isdigit() and 1 <= int(choice) <= len(model_files):
                model_path = os.path.join(model_dir, model_files[int(choice)-1])
            else:
                model_path = choice
        else:
            model_path = input("\nNhập đường dẫn model: ").strip()
        
        print("\n📹 Chế độ test:")
        print("  1. Webcam (real-time)")
        print("  2. Video file")
        print("  3. Image file")
        print("  4. Folder (nhiều ảnh)")
        
        mode_choice = input("\nChọn chế độ (1-4): ").strip()
        
        modes = {
            '1': 'webcam',
            '2': 'video',
            '3': 'image',
            '4': 'folder'
        }
        
        mode = modes.get(mode_choice, 'webcam')
        
        # Khởi tạo detector
        detector = DeepFakeDetector(model_path)
        
        if mode == 'webcam':
            detector.test_webcam()
        elif mode == 'video':
            video_path = input("\nNhập đường dẫn video: ").strip()
            save = input("Lưu kết quả? (y/n): ").strip().lower() == 'y'
            detector.test_video(video_path, save_output=save)
        elif mode == 'image':
            image_path = input("\nNhập đường dẫn ảnh: ").strip()
            detector.test_image(image_path, save_output=True)
        elif mode == 'folder':
            folder_path = input("\nNhập đường dẫn folder: ").strip()
            detector.test_folder(folder_path, save_output=True)
    else:
        main()
