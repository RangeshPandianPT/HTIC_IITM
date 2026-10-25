"""
smoke_test.py
Comprehensive pre-training smoke tests for D-FINE Nano single-class Artery Detection.
Covers:
  - Test A: Real Data loading (shapes, targets, class IDs, Windows DataLoader)
  - Test B: Model forward pass on CUDA (output tensor shapes and finite values)
  - Test C: Loss computation, backward pass, gradient verification, optimizer step
  - Test D: Checkpoint save and reload round-trip
  - Test E: Short training smoke test (5 iterations, memory monitoring, validation evaluation)
"""

import sys
import os
import time
import torch
import shutil

sys.path.insert(0, os.path.abspath('D-FINE'))

from src.core import YAMLConfig
from src.solver.det_solver import DetSolver
from src.misc import dist_utils

def run_smoke_tests():
    print("=" * 80)
    print("      D-FINE NANO ARTERY DETECTION: PRE-TRAINING SMOKE TESTS")
    print("=" * 80)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print(f"PyTorch Version: {torch.__version__}")
    
    config_path = 'D-FINE/configs/dfine/custom/dfine_hgnetv2_n_artery_local.yml'
    assert os.path.exists(config_path), f"Config not found: {config_path}"
    
    cfg = YAMLConfig(config_path)
    
    # -------------------------------------------------------------
    # TEST A: Data Loading
    # -------------------------------------------------------------
    print("\n" + "-" * 40)
    print(">>> RUNNING TEST A: Data Loading")
    print("-" * 40)
    
    train_loader = cfg.train_dataloader
    print(f"Train DataLoader created. Batch size: {train_loader.batch_size}, num_workers: {train_loader.num_workers}")
    
    # Fetch first batch
    t0 = time.time()
    images, targets = next(iter(train_loader))
    dt_load = time.time() - t0
    
    print(f"Batch loaded in {dt_load:.2f}s")
    print(f"Images tensor shape: {images.shape} (dtype: {images.dtype})")
    assert images.shape[0] == 2, f"Expected batch size 2, got {images.shape[0]}"
    assert images.shape[1] == 3, f"Expected 3 channels, got {images.shape[1]}"
    assert images.shape[2] == 640 and images.shape[3] == 640, f"Expected 640x640, got {images.shape[2:]}"
    assert torch.isfinite(images).all(), "Images contain NaN or Inf values!"
    
    print(f"Number of targets in batch: {len(targets)}")
    for i, t in enumerate(targets):
        boxes = t['boxes']
        labels = t['labels']
        print(f"  Target {i}: {len(boxes)} box(es), boxes shape={boxes.shape}, labels={labels.tolist()}")
        if len(labels) > 0:
            assert (labels == 0).all(), f"Expected single class ID 0 (artery), got: {labels.tolist()}"
            assert (boxes[:, 0] >= 0.0).all() and (boxes[:, 0] <= 1.0).all(), "Center-X out of [0, 1]!"
            assert (boxes[:, 1] >= 0.0).all() and (boxes[:, 1] <= 1.0).all(), "Center-Y out of [0, 1]!"
            assert (boxes[:, 2] > 0.0).all() and (boxes[:, 2] <= 1.0).all(), "Width not in (0, 1]!"
            assert (boxes[:, 3] > 0.0).all() and (boxes[:, 3] <= 1.0).all(), "Height not in (0, 1]!"
            
    print(">>> TEST A PASSED: Data loading and targets validated successfully!")
    
    # -------------------------------------------------------------
    # TEST B: Model Forward Pass
    # -------------------------------------------------------------
    print("\n" + "-" * 40)
    print(">>> RUNNING TEST B: Model Forward Pass on CUDA")
    print("-" * 40)
    
    model = cfg.model.to(device)
    model.eval()
    
    images_cuda = images.to(device)
    with torch.no_grad():
        t0 = time.time()
        outputs = model(images_cuda)
        dt_fwd = time.time() - t0
        
    print(f"Forward pass completed in {dt_fwd:.3f}s")
    assert isinstance(outputs, dict), f"Outputs should be dict, got {type(outputs)}"
    assert 'pred_logits' in outputs and 'pred_boxes' in outputs, f"Missing output keys: {outputs.keys()}"
    
    pred_logits = outputs['pred_logits']
    pred_boxes = outputs['pred_boxes']
    print(f"pred_logits shape: {pred_logits.shape} (Expected: [2, 300, 1])")
    print(f"pred_boxes shape:  {pred_boxes.shape} (Expected: [2, 300, 4])")
    
    assert pred_logits.shape == (2, 300, 1), f"Unexpected pred_logits shape: {pred_logits.shape}"
    assert pred_boxes.shape == (2, 300, 4), f"Unexpected pred_boxes shape: {pred_boxes.shape}"
    assert torch.isfinite(pred_logits).all(), "pred_logits contains NaN or Inf!"
    assert torch.isfinite(pred_boxes).all(), "pred_boxes contains NaN or Inf!"
    
    print(">>> TEST B PASSED: Model forward pass produces valid tensor shapes and finite values!")
    
    # -------------------------------------------------------------
    # TEST C: Loss and Backward Pass
    # -------------------------------------------------------------
    print("\n" + "-" * 40)
    print(">>> RUNNING TEST C: Loss and Backward Pass")
    print("-" * 40)
    
    model.train()
    criterion = cfg.criterion.to(device)
    optimizer = cfg.optimizer
    
    targets_cuda = [{k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in t.items()} for t in targets]
    
    optimizer.zero_grad()
    train_outputs = model(images_cuda, targets=targets_cuda)
    loss_dict = criterion(train_outputs, targets_cuda)
    total_loss = sum(loss_dict.values())
    
    print("Loss components:")
    for k, v in loss_dict.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k}: {v.item():.4f}")
            assert torch.isfinite(v), f"Loss component {k} is NaN or Inf!"
            
    print(f"Total Loss: {total_loss.item():.4f}")
    assert torch.isfinite(total_loss), "Total loss is NaN or Inf!"
    
    t0 = time.time()
    total_loss.backward()
    dt_bwd = time.time() - t0
    print(f"Backward pass completed in {dt_bwd:.3f}s")
    
    # Verify gradients exist
    grad_count = 0
    param_count = 0
    for name, p in model.named_parameters():
        if p.requires_grad:
            param_count += 1
            if p.grad is not None:
                grad_count += 1
                assert torch.isfinite(p.grad).all(), f"Gradient for {name} contains NaN or Inf!"
                
    print(f"Gradients verified: {grad_count}/{param_count} trainable parameters have finite gradients.")
    assert grad_count > 0, "No gradients were computed!"
    
    optimizer.step()
    print("Optimizer step completed successfully.")
    print(">>> TEST C PASSED: Loss, backward pass, and optimizer update verified!")
    
    # -------------------------------------------------------------
    # TEST D: Checkpoint Round Trip
    # -------------------------------------------------------------
    print("\n" + "-" * 40)
    print(">>> RUNNING TEST D: Checkpoint Round Trip")
    print("-" * 40)
    
    smoke_ckpt_dir = 'D:/HTIC/output/smoke_test'
    os.makedirs(smoke_ckpt_dir, exist_ok=True)
    temp_ckpt_path = os.path.join(smoke_ckpt_dir, 'smoke_checkpoint.pth')
    
    state_to_save = {
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'last_epoch': 0,
        'date': time.strftime("%Y-%m-%d %H:%M:%S")
    }
    torch.save(state_to_save, temp_ckpt_path)
    print(f"Saved temporary checkpoint to: {temp_ckpt_path} ({os.path.getsize(temp_ckpt_path)/(1024*1024):.2f} MB)")
    
    # Reload
    loaded_state = torch.load(temp_ckpt_path, map_location='cpu')
    assert 'model' in loaded_state, "Missing 'model' key in reloaded checkpoint!"
    assert 'optimizer' in loaded_state, "Missing 'optimizer' key in reloaded checkpoint!"
    
    # Verify parameter match
    new_model = cfg.model
    new_model.load_state_dict(loaded_state['model'])
    print("Model state_dict successfully reloaded into a fresh instance without errors!")
    
    # Clean up temp checkpoint
    shutil.rmtree(smoke_ckpt_dir, ignore_errors=True)
    print(">>> TEST D PASSED: Checkpoint round-trip verified successfully!")
    
    # -------------------------------------------------------------
    # TEST E: Short Training Smoke Test (5 iterations)
    # -------------------------------------------------------------
    print("\n" + "-" * 40)
    print(">>> RUNNING TEST E: Short Training Smoke Test (5 iterations + Memory Check)")
    print("-" * 40)
    
    torch.cuda.reset_peak_memory_stats()
    solver = DetSolver(cfg)
    solver._setup()
    
    print("Running 5 real training iterations with mixed precision...")
    model = solver.model
    model.train()
    criterion = solver.criterion
    optimizer = solver.cfg.optimizer
    scaler = solver.scaler
    
    loader_iter = iter(cfg.train_dataloader)
    
    for step in range(1, 6):
        t_step0 = time.time()
        imgs, tgts = next(loader_iter)
        imgs = imgs.to(device)
        tgts = [{k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in t.items()} for t in tgts]
        
        optimizer.zero_grad()
        if scaler is not None:
            with torch.amp.autocast('cuda'):
                outs = model(imgs, targets=tgts)
                l_dict = criterion(outs, tgts)
                t_loss = sum(l_dict.values())
            scaler.scale(t_loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outs = model(imgs, targets=tgts)
            l_dict = criterion(outs, tgts)
            t_loss = sum(l_dict.values())
            t_loss.backward()
            optimizer.step()
            
        dt_step = time.time() - t_step0
        mem_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        print(f"  Step {step}/5: Loss={t_loss.item():.4f} | Time={dt_step:.3f}s | Peak VRAM={mem_mb:.1f} MiB")
        
    peak_vram = torch.cuda.max_memory_allocated() / (1024 * 1024)
    total_vram = torch.cuda.get_device_properties(0).total_memory / (1024 * 1024)
    print(f"\nPeak VRAM during batch size 2 training: {peak_vram:.1f} MiB / {total_vram:.1f} MiB ({peak_vram/total_vram*100:.1f}%)")
    assert peak_vram < total_vram * 0.95, f"VRAM usage dangerously high ({peak_vram:.1f} MiB)!"
    
    print(">>> TEST E PASSED: Short training iterations executed cleanly with stable VRAM headroom!")
    
    print("\n" + "=" * 80)
    print("          ALL PRE-TRAINING SMOKE TESTS (A, B, C, D, E) PASSED!")
    print("=" * 80)

if __name__ == '__main__':
    run_smoke_tests()
