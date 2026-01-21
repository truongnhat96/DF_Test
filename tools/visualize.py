"""
Công cụ Visualization cho G2DMNet

Bao gồm:
1. Visualize feature maps từ các module
2. Visualize DECAM attention maps
3. So sánh predictions của nhiều models
4. GradCAM visualization

Cách sử dụng:
    python tools/visualize.py --image path/to/image.jpg --model path/to/model.pth
"""

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import cv2
from PIL import Image
import os
import argparse
import sys

# Thêm thư mục gốc vào path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from network.G2DMNet import G2DMNet
from torchvision import transforms


# =============================================================================
# FEATURE MAP VISUALIZATION
# =============================================================================

def visualize_feature_maps(model, image_path, save_dir='visualizations/feature_maps'):
    """
    Visualize feature maps từ các module
    
    Args:
        model: G2DMNet instance
        image_path: Đường dẫn ảnh input
        save_dir: Thư mục lưu kết quả
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Load and preprocess image
    img = Image.open(image_path).convert('RGB')
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    x = transform(img).unsqueeze(0)
    
    model.eval()
    device = next(model.parameters()).device
    x = x.to(device)
    
    # Dictionary để lưu outputs
    features = {}
    
    # Hook functions
    def get_hook(name):
        def hook(module, input, output):
            features[name] = output.detach()
        return hook
    
    # Register hooks
    hooks = []
    if model.gsftm is not None:
        hooks.append(model.gsftm.register_forward_hook(get_hook('gsftm')))
    if model.csmiam is not None:
        hooks.append(model.csmiam.register_forward_hook(get_hook('csmiam')))
    hooks.append(model.features.register_forward_hook(get_hook('efficientnet')))
    
    # Forward pass
    with torch.no_grad():
        logits, _ = model(x)
        probs = F.softmax(logits, dim=1)
        pred = probs.argmax(1).item()
        confidence = probs[0, pred].item()
    
    # Remove hooks
    for hook in hooks:
        hook.remove()
    
    # Visualize GSFTM features
    if 'gsftm' in features:
        gsftm_feat = features['gsftm'][0].cpu().numpy()  # (128, H, W)
        
        # Chọn 12 channels đầu tiên
        fig, axes = plt.subplots(3, 4, figsize=(16, 12))
        for i in range(12):
            ax = axes[i // 4, i % 4]
            feat = gsftm_feat[i]
            im = ax.imshow(feat, cmap='viridis')
            ax.set_title(f'GSFTM Channel {i}')
            ax.axis('off')
            plt.colorbar(im, ax=ax)
        
        plt.suptitle(f'GSFTM Feature Maps\nPrediction: {"FAKE" if pred == 1 else "REAL"} '
                     f'(Confidence: {confidence:.2%})', fontsize=14)
        plt.tight_layout()
        plt.savefig(f'{save_dir}/gsftm_features.png', dpi=150, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved GSFTM features to {save_dir}/gsftm_features.png")
    
    # Visualize CSMIAM features
    if 'csmiam' in features:
        csmiam_feat = features['csmiam'][0].cpu().numpy()  # (64, H, W)
        
        fig, axes = plt.subplots(3, 4, figsize=(16, 12))
        for i in range(12):
            ax = axes[i // 4, i % 4]
            feat = csmiam_feat[i]
            im = ax.imshow(feat, cmap='plasma')
            ax.set_title(f'CSMIAM Channel {i}')
            ax.axis('off')
            plt.colorbar(im, ax=ax)
        
        plt.suptitle(f'CSMIAM Feature Maps (After Attention)', fontsize=14)
        plt.tight_layout()
        plt.savefig(f'{save_dir}/csmiam_features.png', dpi=150, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved CSMIAM features to {save_dir}/csmiam_features.png")
    
    # Visualize EfficientNet features
    if 'efficientnet' in features:
        eff_feat = features['efficientnet'][0].cpu().numpy()  # (1280, 7, 7)
        
        # Chọn 12 channels ngẫu nhiên
        indices = np.random.choice(eff_feat.shape[0], 12, replace=False)
        
        fig, axes = plt.subplots(3, 4, figsize=(16, 12))
        for idx, i in enumerate(indices):
            ax = axes[idx // 4, idx % 4]
            feat = eff_feat[i]
            im = ax.imshow(feat, cmap='hot')
            ax.set_title(f'EfficientNet Ch {i}')
            ax.axis('off')
            plt.colorbar(im, ax=ax)
        
        plt.suptitle(f'EfficientNet-B0 Feature Maps', fontsize=14)
        plt.tight_layout()
        plt.savefig(f'{save_dir}/efficientnet_features.png', dpi=150, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved EfficientNet features to {save_dir}/efficientnet_features.png")


# =============================================================================
# DECAM ATTENTION VISUALIZATION
# =============================================================================

def visualize_decam_attention(model, image_path, save_dir='visualizations/decam'):
    """
    Visualize DECAM attention maps
    
    Args:
        model: G2DMNet instance with DECAM
        image_path: Đường dẫn ảnh
        save_dir: Thư mục lưu
    """
    os.makedirs(save_dir, exist_ok=True)
    
    if model.decam is None:
        print("⚠ Model không có DECAM module!")
        return
    
    # Load image
    img = Image.open(image_path).convert('RGB')
    img_display = np.array(img.resize((224, 224)))
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    x = transform(img).unsqueeze(0)
    
    model.eval()
    device = next(model.parameters()).device
    x = x.to(device)
    
    # Get features and probability map
    with torch.no_grad():
        logits, features, prob_map = model.extract_features(x)
        
        # Get DECAM attention
        _, attention = model.decam(features, prob_map)
        attention = attention[0].cpu().numpy()  # (7, 7)
        
        # Get prediction
        probs = F.softmax(logits, dim=1)
        pred = probs.argmax(1).item()
        confidence = probs[0, pred].item()
    
    # Resize attention to image size
    attention_resized = cv2.resize(attention, (224, 224))
    attention_resized = (attention_resized - attention_resized.min()) / \
                        (attention_resized.max() - attention_resized.min() + 1e-8)
    
    # Create heatmap
    heatmap = cv2.applyColorMap(
        (attention_resized * 255).astype(np.uint8), 
        cv2.COLORMAP_JET
    )
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    # Overlay
    overlay = cv2.addWeighted(img_display, 0.6, heatmap, 0.4, 0)
    
    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    axes[0].imshow(img_display)
    axes[0].set_title('Original Image', fontsize=12)
    axes[0].axis('off')
    
    axes[1].imshow(attention_resized, cmap='hot')
    axes[1].set_title('DECAM Attention Map', fontsize=12)
    axes[1].axis('off')
    
    axes[2].imshow(overlay)
    axes[2].set_title('Overlay', fontsize=12)
    axes[2].axis('off')
    
    pred_label = 'FAKE' if pred == 1 else 'REAL'
    plt.suptitle(f'DECAM Attention Visualization\n'
                 f'Prediction: {pred_label} (Confidence: {confidence:.2%})', 
                 fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/decam_attention.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Saved DECAM attention to {save_dir}/decam_attention.png")
    print(f"  Prediction: {pred_label} ({confidence:.2%})")


# =============================================================================
# MODEL COMPARISON
# =============================================================================

def compare_models(models_dict, image_path, save_dir='visualizations/comparison'):
    """
    So sánh predictions của nhiều models
    
    Args:
        models_dict: {'model_name': model_instance}
        image_path: Đường dẫn ảnh
        save_dir: Thư mục lưu
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Load image
    img = Image.open(image_path).convert('RGB')
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    x = transform(img).unsqueeze(0)
    
    results = {}
    
    for name, model in models_dict.items():
        model.eval()
        device = next(model.parameters()).device
        x_device = x.to(device)
        
        with torch.no_grad():
            logits, _ = model(x_device)
            probs = F.softmax(logits, dim=1)
            pred = probs.argmax(1).item()
            confidence = probs[0, pred].item()
            
            results[name] = {
                'prediction': 'FAKE' if pred == 1 else 'REAL',
                'confidence': confidence,
                'prob_real': probs[0, 0].item(),
                'prob_fake': probs[0, 1].item(),
            }
    
    # Print results
    print(f"\n{'='*80}")
    print(f"  MODEL COMPARISON - Image: {os.path.basename(image_path)}")
    print(f"{'='*80}")
    print(f"{'Model':<25} {'Prediction':<10} {'Confidence':<12} {'P(Real)':<10} {'P(Fake)':<10}")
    print(f"{'-'*80}")
    
    for name, res in results.items():
        print(f"{name:<25} {res['prediction']:<10} "
              f"{res['confidence']:>10.2%}  "
              f"{res['prob_real']:>10.2%} "
              f"{res['prob_fake']:>10.2%}")
    
    # Visualize
    fig, ax = plt.subplots(figsize=(12, 6))
    
    model_names = list(results.keys())
    real_probs = [results[n]['prob_real'] for n in model_names]
    fake_probs = [results[n]['prob_fake'] for n in model_names]
    
    x_pos = np.arange(len(model_names))
    width = 0.35
    
    ax.bar(x_pos - width/2, real_probs, width, label='P(Real)', color='green', alpha=0.7)
    ax.bar(x_pos + width/2, fake_probs, width, label='P(Fake)', color='red', alpha=0.7)
    
    ax.set_ylabel('Probability', fontsize=12)
    ax.set_title(f'Model Predictions Comparison\n{os.path.basename(image_path)}', 
                 fontsize=14, fontweight='bold')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(model_names, rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/model_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\n✓ Saved comparison to {save_dir}/model_comparison.png")


# =============================================================================
# MAIN CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='Visualize G2DMNet features and predictions')
    parser.add_argument('--image', type=str, required=True, help='Path to input image')
    parser.add_argument('--model', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--mode', type=str, default='all', 
                       choices=['features', 'decam', 'all'],
                       help='Visualization mode')
    parser.add_argument('--output', type=str, default='visualizations',
                       help='Output directory')
    parser.add_argument('--no-gsftm', action='store_true', help='Model without GSFTM')
    parser.add_argument('--no-csmiam', action='store_true', help='Model without CSMIAM')
    parser.add_argument('--no-decam', action='store_true', help='Model without DECAM')
    
    args = parser.parse_args()
    
    # Check image exists
    if not os.path.exists(args.image):
        print(f"❌ Image not found: {args.image}")
        return
    
    # Check model exists
    if not os.path.exists(args.model):
        print(f"❌ Model checkpoint not found: {args.model}")
        return
    
    # Load model
    print(f"\nLoading model from {args.model}...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = G2DMNet(
        num_classes=2,
        pretrain=False,
        use_gsftm=not args.no_gsftm,
        use_csmiam=not args.no_csmiam,
        use_decam=not args.no_decam,
    ).to(device)
    
    model.load_state_dict(torch.load(args.model, map_location=device))
    model.eval()
    
    print(f"✓ Model loaded successfully")
    print(f"  - Device: {device}")
    print(f"  - GSFTM: {not args.no_gsftm}")
    print(f"  - CSMIAM: {not args.no_csmiam}")
    print(f"  - DECAM: {not args.no_decam}")
    
    # Run visualizations
    if args.mode in ['features', 'all']:
        print(f"\n[1] Visualizing feature maps...")
        visualize_feature_maps(model, args.image, 
                              save_dir=f'{args.output}/feature_maps')
    
    if args.mode in ['decam', 'all']:
        if not args.no_decam:
            print(f"\n[2] Visualizing DECAM attention...")
            visualize_decam_attention(model, args.image,
                                     save_dir=f'{args.output}/decam')
        else:
            print(f"\n[2] Skipping DECAM (model has no DECAM module)")
    
    print(f"\n✓ All visualizations completed!")
    print(f"  Results saved to: {args.output}/")


if __name__ == '__main__':
    main()
