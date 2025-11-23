#!/usr/bin/env python3
"""
Quick script to check training progress
"""
import os
import time

def check_training_progress():
    """Check if training is running and show progress"""
    
    print("🔍 Checking Training Status...")
    print("=" * 60)
    
    # Check if results directory exists
    if os.path.exists("results/better_baseline"):
        print("✅ Training directory exists")
        
        # Check for checkpoints
        checkpoints = [d for d in os.listdir("results/better_baseline") 
                      if d.startswith("checkpoint")]
        
        if checkpoints:
            print(f"✅ Found {len(checkpoints)} checkpoint(s)")
            for cp in sorted(checkpoints):
                print(f"   - {cp}")
        else:
            print("⏳ No checkpoints yet (training in progress)")
        
        # Check for final model
        if os.path.exists("results/better_baseline/pytorch_model.bin") or \
           os.path.exists("results/better_baseline/model.safetensors"):
            print("✅ Final model saved - Training complete!")
            return True
        else:
            print("⏳ Training still in progress...")
            return False
    else:
        print("⏳ Training not started yet or directory not created")
        return False

def estimate_time_remaining():
    """Estimate remaining training time"""
    print("\n⏱️  Training Estimates:")
    print("   - Total steps: 270 (90 per epoch × 3 epochs)")
    print("   - Speed: ~2.3 seconds per step")
    print("   - Total time: ~10-12 minutes per epoch")
    print("   - Full training: ~30-40 minutes")
    print("\n💡 Tip: Training runs in background. You can close terminal!")

if __name__ == "__main__":
    is_complete = check_training_progress()
    
    if not is_complete:
        estimate_time_remaining()
    else:
        print("\n🎉 Training Complete! Run comparison scripts:")
        print("   python3 compare_models.py")
        print("   python3 detailed_comparison.py")