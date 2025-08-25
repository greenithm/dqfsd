#!/usr/bin/env python3
"""
Test script to verify the fixed training issues
"""

import subprocess
import sys

def test_training_with_zero_episodes():
    """Test training with some models having 0 episodes"""
    print("Testing training with zero episodes for some models...")
    
    cmd = [
        sys.executable, "comparison/agent_comparison.py",
        "--battery-capacity", "2000",
        "--inverter-power", "1000", 
        "--dqn-episodes", "0",    # Should be excluded from training
        "--ppo-episodes", "5",    # Small number for quick test
        "--a3c-episodes", "10",   # Small number for quick test  
        "--dqfsd-episodes", "0",  # Should be excluded from training
        "--output-dir", "test_fixed_output"
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        print("STDOUT:")
        print(result.stdout)
        if result.stderr:
            print("STDERR:")
            print(result.stderr)
        print(f"Return code: {result.returncode}")
        return result.returncode == 0
    except subprocess.TimeoutExpired:
        print("Test timed out after 5 minutes")
        return False
    except Exception as e:
        print(f"Error running test: {e}")
        return False

if __name__ == "__main__":
    success = test_training_with_zero_episodes()
    if success:
        print("✓ Test passed: Fixed training works correctly")
    else:
        print("✗ Test failed: Issues still exist")
    sys.exit(0 if success else 1)