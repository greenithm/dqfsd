#!/usr/bin/env python3
"""
Test script to demonstrate chart generation from JSON results

This script tests all three methods of generating charts from saved JSON results.
"""

import os
from comparison.agent_comparison import AgentComparison

# Test JSON file path (adjust to your actual JSON file)
json_file = "Results/agent_comparison/comparison_results_20250815_001325.json"

print("="*60)
print("TESTING CHART GENERATION FROM JSON")
print("="*60)

# Method 1: Using class method directly
print("\n1. Testing generate_charts_from_json()...")
try:
    comparison = AgentComparison.generate_charts_from_json(
        json_file_path=json_file,
        output_dir="test_method1"
    )
    if comparison:
        print("✓ SUCCESS: Charts generated using class method")
    else:
        print("✗ FAILED: generate_charts_from_json returned None")
except Exception as e:
    print(f"✗ ERROR: {e}")

# Method 2: Using comprehensive analysis
print("\n2. Testing load_and_analyze_results()...")
try:
    comparison = AgentComparison.load_and_analyze_results(
        json_file_path=json_file,
        output_dir="test_method2"
    )
    if comparison:
        print("✓ SUCCESS: Comprehensive analysis completed")
    else:
        print("✗ FAILED: load_and_analyze_results returned None")
except Exception as e:
    print(f"✗ ERROR: {e}")

print("\n" + "="*60)
print("TEST COMPLETE")
print("="*60)
print("Check the following directories for generated charts:")
print("  - test_method1/")
print("  - test_method2/")