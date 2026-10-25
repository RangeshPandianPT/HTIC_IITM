"""
smoke_test_patient_split.py
Smoke test for patient-independent single-class artery detection pipeline.
"""

import sys
import os
import time
import torch
import shutil

WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(WORKSPACE_ROOT, 'D-FINE'))

from src.core import YAMLConfig
from src.solver.det_solver import DetSolver

def run_patient_smoke_test():
    print("=" * 80)
    print("   SMOKE TEST: PATIENT-INDEPENDENT SINGLE-CLASS ARTERY DETECTION")
    print("=" * 80)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    
    config_path = os.path.join(WORKSPACE_ROOT, 'D-FINE', 'configs', 'dfine', 'custom', 'dfine_hgnetv2_n_patient_split.yml')
    cfg = YAMLConfig(config_path)
    
    # 1. Data Loading Test
    print("\n--- 1. Data Loading Test (Batch Size 4) ---")
    t0 = time.time()
    loader = cfg.train_dataloader
    images, targets = next(iter(loader))
    dt_load = time.time() - t0
    print(f"  Batch loaded in {dt_load:.3f}s. Image shape: {images.shape}")
    assert images.shape == (4, 3, 640, 640), f"Unexpected image shape: {images.shape}"
    assert len(targets) == 4, f"Expected 4 targets, got {len(targets)}"
    for idx, t in enumerate(targets):
        print(f"    Target {idx}: {len(t['boxes'])} box(es), labels: {t['labels'].tolist()}")
        if len(t['labels']) > 0:
            assert (t['labels'] == 0).all(), "Class ID not 0!"
    print("  Data Loading: PASSED")
    
    # 2. Model Forward Pass on CUDA
    print("\n--- 2. Model Forward Pass on CUDA ---")
    model = cfg.model.to(device)
    model.eval()
    images_cuda = images.to(device)
    with torch.no_grad():
        t0 = time.time()
        outputs = model(images_cuda)
        dt_fwd = time.time() - t0
    print(f"  Forward pass in {dt_fwd:.3f}s. pred_logits: {outputs['pred_logits'].shape}, pred_boxes: {outputs['pred_boxes'].shape}")
    assert outputs['pred_logits'].shape == (4, 300, 1), f"Unexpected logits shape: {outputs['pred_logits'].shape}"
    assert outputs['pred_boxes'].shape == (4, 300, 4), f"Unexpected boxes shape: {outputs['pred_boxes'].shape}"
    assert torch.isfinite(outputs['pred_logits']).all() and torch.isfinite(outputs['pred_boxes']).all()
    print("  Model Forward Pass: PASSED")
    
    # 3. Loss & Backward Pass
    print("\n--- 3. Loss & Backward Pass ---")
    model.train()
    criterion = cfg.criterion.to(device)
    optimizer = cfg.optimizer
    targets_cuda = [{k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in t.items()} for t in targets]
    
    optimizer.zero_grad()
    with torch.amp.autocast('cuda'):
        outs = model(images_cuda, targets=targets_cuda)
        loss_dict = criterion(outs, targets_cuda)
        total_loss = sum(loss_dict.values())
        
    print(f"  Total Loss computed: {total_loss.item():.4f}")
    assert torch.isfinite(total_loss), "Loss is not finite!"
    
    scaler = cfg.scaler
    scaler.scale(total_loss).backward()
    
    grad_count = sum(1 for p in model.parameters() if p.requires_grad and p.grad is not None)
    print(f"  Gradients computed on {grad_count} trainable parameters.")
    assert grad_count > 0, "No gradients!"
    scaler.step(optimizer)
    scaler.update()
    print("  Loss & Backward Pass: PASSED")
    
    # 4. Checkpoint Save / Reload
    print("\n--- 4. Checkpoint Round Trip ---")
    temp_dir = 'D:/HTIC/output/smoke_test_patient'
    os.makedirs(temp_dir, exist_ok=True)
    temp_p = os.path.join(temp_dir, 'ckpt.pth')
    torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict()}, temp_p)
    reloaded = torch.load(temp_p, map_location='cpu')
    assert 'model' in reloaded and 'optimizer' in reloaded
    shutil.rmtree(temp_dir, ignore_errors=True)
    print("  Checkpoint Save / Reload: PASSED")
    
    # 5. Short Training Iterations & VRAM Check
    print("\n--- 5. Short Training Iterations (5 steps) & VRAM Check ---")
    torch.cuda.reset_peak_memory_stats()
    loader_iter = iter(loader)
    for s in range(1, 6):
        t0 = time.time()
        imgs, tgts = next(loader_iter)
        imgs = imgs.to(device)
        tgts = [{k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in t.items()} for t in tgts]
        optimizer.zero_grad()
        with torch.amp.autocast('cuda'):
            outs = model(imgs, targets=tgts)
            l = sum(criterion(outs, tgts).values())
        scaler.scale(l).backward()
        scaler.step(optimizer)
        scaler.update()
        dt = time.time() - t0
        vram = torch.cuda.max_memory_allocated() / (1024*1024)
        print(f"    Step {s}/5: Loss={l.item():.4f} | Time={dt:.3f}s | Peak VRAM={vram:.1f} MiB")
        
    final_vram = torch.cuda.max_memory_allocated() / (1024*1024)
    print(f"  Peak VRAM across 5 steps: {final_vram:.1f} MiB / 4093.5 MiB ({final_vram/4093.5*100:.1f}%)")
    assert final_vram < 3000, "VRAM exceeds safety limit!"
    print("  Short Training & VRAM: PASSED")
    
    print("\n" + "=" * 80)
    print("  >>> ALL SMOKE TESTS ON PATIENT-INDEPENDENT DATASET PASSED! <<<")
    print("=" * 80)

if __name__ == '__main__':
    run_patient_smoke_test()
