"""
Script tự động chạy Ablation Study
Tắt từng module và đo performance

Cách sử dụng:
    python experiments/run_ablation.py
"""

import os
import sys
import json
import subprocess
from datetime import datetime

# Thêm thư mục gốc vào path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


def modify_config(gsftm=True, csmiam=True, decam=True):
    """
    Sửa file utils/config.py để bật/tắt các module
    
    Args:
        gsftm: Bật/tắt GSFTM
        csmiam: Bật/tắt CSMIAM
        decam: Bật/tắt DECAM
    """
    config_path = 'utils/config.py'
    
    with open(config_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    # Tìm và sửa các dòng config
    for i, line in enumerate(lines):
        if "'use_gsftm':" in line:
            lines[i] = f"        'use_gsftm': {gsftm},\n"
        elif "'use_csmiam':" in line:
            lines[i] = f"        'use_csmiam': {csmiam},\n"
        elif "'use_decam':" in line:
            lines[i] = f"        'use_decam': {decam},\n"
    
    with open(config_path, 'w', encoding='utf-8') as f:
        f.writelines(lines)
    
    print(f"✓ Config updated: GSFTM={gsftm}, CSMIAM={csmiam}, DECAM={decam}")


def run_experiment(name, gsftm, csmiam, decam, train_only=False):
    """
    Chạy một experiment
    
    Args:
        name: Tên experiment
        gsftm, csmiam, decam: Module configs
        train_only: Chỉ train, không test
    
    Returns:
        dict: Kết quả experiment
    """
    print(f"\n{'='*70}")
    print(f"  EXPERIMENT: {name}")
    print(f"{'='*70}")
    
    # Modify config
    modify_config(gsftm, csmiam, decam)
    
    # Run training
    print(f"\n[1/2] Training model...")
    train_result = subprocess.run(
        ['python', 'train.py'],
        capture_output=True,
        text=True
    )
    
    if train_result.returncode != 0:
        print(f"❌ Training failed!")
        print(train_result.stderr)
        return None
    
    print(f"✓ Training completed")
    
    if train_only:
        return {'name': name, 'status': 'trained'}
    
    # Run testing
    print(f"\n[2/2] Testing model...")
    test_result = subprocess.run(
        ['python', 'test.py'],
        capture_output=True,
        text=True
    )
    
    if test_result.returncode != 0:
        print(f"❌ Testing failed!")
        print(test_result.stderr)
        return None
    
    print(f"✓ Testing completed")
    
    # Parse results (từ evaluation_results/)
    results_files = [f for f in os.listdir('evaluation_results') 
                     if f.endswith('.json')]
    if results_files:
        latest_result = sorted(results_files)[-1]
        with open(f'evaluation_results/{latest_result}', 'r') as f:
            metrics = json.load(f)
        
        return {
            'name': name,
            'config': {'gsftm': gsftm, 'csmiam': csmiam, 'decam': decam},
            'metrics': metrics,
            'timestamp': datetime.now().isoformat()
        }
    
    return None


def main():
    """Chạy toàn bộ ablation study"""
    
    # Định nghĩa các experiments
    experiments = [
        # Baseline
        {
            'name': 'E0_Baseline_NoModules',
            'gsftm': False,
            'csmiam': False,
            'decam': False,
        },
        # Single module
        {
            'name': 'E1_GSFTM_Only',
            'gsftm': True,
            'csmiam': False,
            'decam': False,
        },
        {
            'name': 'E2_CSMIAM_Only',
            'gsftm': False,
            'csmiam': True,
            'decam': False,
        },
        {
            'name': 'E3_DECAM_Only',
            'gsftm': False,
            'csmiam': False,
            'decam': True,
        },
        # Pairs
        {
            'name': 'E4_GSFTM_CSMIAM',
            'gsftm': True,
            'csmiam': True,
            'decam': False,
        },
        {
            'name': 'E5_GSFTM_DECAM',
            'gsftm': True,
            'csmiam': False,
            'decam': True,
        },
        {
            'name': 'E6_CSMIAM_DECAM',
            'gsftm': False,
            'csmiam': True,
            'decam': True,
        },
        # Full model
        {
            'name': 'E7_Full_Model',
            'gsftm': True,
            'csmiam': True,
            'decam': True,
        },
    ]
    
    print(f"\n{'='*70}")
    print(f"  ABLATION STUDY - TỔNG CỘNG {len(experiments)} EXPERIMENTS")
    print(f"{'='*70}")
    
    all_results = []
    
    for i, exp in enumerate(experiments, 1):
        print(f"\n\nProgress: [{i}/{len(experiments)}]")
        
        result = run_experiment(
            name=exp['name'],
            gsftm=exp['gsftm'],
            csmiam=exp['csmiam'],
            decam=exp['decam'],
            train_only=False
        )
        
        if result:
            all_results.append(result)
            print(f"✓ Experiment {exp['name']} completed successfully")
        else:
            print(f"✗ Experiment {exp['name']} failed")
    
    # Save all results
    os.makedirs('experiments/results', exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_file = f'experiments/results/ablation_study_{timestamp}.json'
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    
    print(f"\n{'='*70}")
    print(f"  ABLATION STUDY COMPLETED")
    print(f"{'='*70}")
    print(f"Results saved to: {output_file}")
    
    # Print summary table
    print(f"\n{'='*70}")
    print(f"  SUMMARY")
    print(f"{'='*70}")
    print(f"{'Experiment':<30} {'GSFTM':<8} {'CSMIAM':<8} {'DECAM':<8} {'AUC':<8}")
    print(f"{'-'*70}")
    
    for result in all_results:
        config = result['config']
        # Giả sử metrics có format: [{'dataset': '...', 'auc': ...}, ...]
        avg_auc = 'N/A'
        if 'metrics' in result and isinstance(result['metrics'], list):
            aucs = [m['auc'] for m in result['metrics'] if 'auc' in m]
            if aucs:
                avg_auc = f"{sum(aucs)/len(aucs):.4f}"
        
        print(f"{result['name']:<30} "
              f"{'✓' if config['gsftm'] else '✗':<8} "
              f"{'✓' if config['csmiam'] else '✗':<8} "
              f"{'✓' if config['decam'] else '✗':<8} "
              f"{avg_auc:<8}")


if __name__ == '__main__':
    main()
