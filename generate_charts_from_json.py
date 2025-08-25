#!/usr/bin/env python3
"""
Standalone Chart Generator from JSON Results

This script generates publication-quality charts from saved agent comparison JSON results
without requiring any training. Perfect for recreating charts, experimenting with
different visualizations, or batch processing multiple result files.

Usage Examples:
    # Generate charts from a single JSON file
    python generate_charts_from_json.py comparison_results_20250814_123456.json
    
    # Generate charts with custom output directory
    python generate_charts_from_json.py results.json --output-dir my_charts
    
    # Comprehensive analysis with detailed statistics
    python generate_charts_from_json.py results.json --analysis
    
    # Batch process multiple JSON files
    python generate_charts_from_json.py results_folder/*.json --batch
    
    # Generate only specific chart types
    python generate_charts_from_json.py results.json --charts comparison convergence loss
"""

import sys
import os
import argparse
import glob
from pathlib import Path

# Add the project root to Python path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from comparison.agent_comparison import AgentComparison

def main():
    parser = argparse.ArgumentParser(
        description='Generate publication-quality charts from saved agent comparison JSON results',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s comparison_results_20250814_123456.json
  %(prog)s results.json --output-dir my_charts --analysis
  %(prog)s results_folder/*.json --batch --output-dir batch_results
  %(prog)s results.json --charts comparison convergence individual
        """
    )
    
    # Primary argument - JSON file(s)
    parser.add_argument('json_files', nargs='+', 
                        help='JSON result file(s) to process. Supports wildcards for batch processing.')
    
    # Output options
    parser.add_argument('--output-dir', '-o', type=str,
                        help='Output directory for generated charts (default: auto-generated)')
    parser.add_argument('--batch', action='store_true',
                        help='Batch processing mode for multiple JSON files')
    
    # Analysis options
    parser.add_argument('--analysis', '-a', action='store_true',
                        help='Perform comprehensive analysis with detailed statistics')
    parser.add_argument('--paper-analysis', action='store_true',
                        help='Generate publication-ready statistical analysis')
    
    # Chart selection
    parser.add_argument('--charts', nargs='+', 
                        choices=['comparison', 'convergence', 'cumulative', 'loss', 'individual', 'table', 'all'],
                        default=['all'],
                        help='Specific chart types to generate (default: all)')
    
    # Verbosity and display options
    parser.add_argument('--quiet', '-q', action='store_true',
                        help='Suppress detailed output')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Enable verbose output')
    parser.add_argument('--no-show', action='store_true',
                        help='Disable chart display (charts will still be saved)')
    parser.add_argument('--separate-charts', action='store_true',
                        help='Generate separate charts for each convergence analysis subplot')
    
    args = parser.parse_args()
    
    # Expand wildcards in file paths
    json_files = []
    for pattern in args.json_files:
        if '*' in pattern or '?' in pattern:
            expanded = glob.glob(pattern)
            if not expanded:
                print(f"Warning: No files found matching pattern: {pattern}")
            json_files.extend(expanded)
        else:
            json_files.append(pattern)
    
    if not json_files:
        print("Error: No JSON files specified or found")
        return 1
    
    # Validate files exist
    valid_files = []
    for json_file in json_files:
        if os.path.exists(json_file):
            valid_files.append(json_file)
        else:
            print(f"Warning: File not found: {json_file}")
    
    if not valid_files:
        print("Error: No valid JSON files found")
        return 1
    
    json_files = valid_files
    
    if not args.quiet:
        print(f"Found {len(json_files)} JSON file(s) to process")
        if args.verbose:
            for f in json_files:
                print(f"  - {f}")
    
    # Process files
    success_count = 0
    
    for i, json_file in enumerate(json_files):
        if not args.quiet:
            print(f"\n{'='*60}")
            print(f"Processing file {i+1}/{len(json_files)}: {os.path.basename(json_file)}")
            print(f"{'='*60}")
        
        try:
            # Determine output directory
            if args.output_dir:
                if args.batch and len(json_files) > 1:
                    # Create subdirectory for each file in batch mode
                    file_basename = Path(json_file).stem
                    output_dir = os.path.join(args.output_dir, file_basename)
                else:
                    output_dir = args.output_dir
            else:
                # Auto-generate output directory with standard structure
                import datetime
                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                output_dir = f"Images/result_comparison/{timestamp}"
            
            # Generate charts or perform analysis
            if args.analysis:
                comparison = AgentComparison.load_and_analyze_results(
                    json_file_path=json_file,
                    output_dir=output_dir,
                    separate_charts=args.separate_charts,
                    show_charts=not args.no_show
                )
            else:
                comparison = generate_selected_charts(
                    json_file_path=json_file,
                    output_dir=output_dir,
                    chart_types=args.charts,
                    verbose=args.verbose and not args.quiet,
                    show_charts=not args.no_show,
                    separate_charts=args.separate_charts
                )
            
            if comparison:
                success_count += 1
                if not args.quiet:
                    print(f"✓ Successfully processed: {json_file}")
                    print(f"  Charts saved to: {output_dir}")
            else:
                print(f"✗ Failed to process: {json_file}")
        
        except Exception as e:
            print(f"✗ Error processing {json_file}: {e}")
            if args.verbose:
                import traceback
                traceback.print_exc()
    
    # Summary
    if not args.quiet:
        print(f"\n{'='*60}")
        print(f"PROCESSING COMPLETE")
        print(f"{'='*60}")
        print(f"Successfully processed: {success_count}/{len(json_files)} files")
        
        if success_count < len(json_files):
            print(f"Failed: {len(json_files) - success_count} files")
            return 1
    
    return 0

def generate_selected_charts(json_file_path, output_dir, chart_types, verbose=False, show_charts=True, separate_charts=False):
    """Generate only selected chart types from JSON results"""
    
    # Load the comparison instance 
    if 'all' in chart_types:
        # Use the comprehensive generation function for all charts
        comparison = AgentComparison.generate_charts_from_json(
            json_file_path=json_file_path,
            output_dir=output_dir
        )
        return comparison
    
    # For selective charts, load data manually and generate specific charts
    import json
    with open(json_file_path, 'r') as f:
        saved_data = json.load(f)
    
    # Create AgentComparison instance
    battery_capacity = saved_data.get('experiment_config', {}).get('battery_capacity', 10)
    inverter_power = saved_data.get('experiment_config', {}).get('inverter_power', 5.0)
    comparison = AgentComparison(battery_capacity=battery_capacity, inverter_power=inverter_power)
    
    # Load results data (handle both 'results' and 'agents' keys)
    comparison.results = saved_data.get('results', saved_data.get('agents', {}))
    comparison.experiment_config = saved_data.get('experiment_config', {})
    comparison.images_subfolder = output_dir
    
    os.makedirs(output_dir, exist_ok=True)
    
    if not comparison.results:
        print("Error: No results data found in JSON file")
        return None
    
    # Generate only specific charts
    if verbose:
        print(f"Generating selected charts: {', '.join(chart_types)}")
    
    try:
        if 'comparison' in chart_types:
            if verbose:
                print("  → Generating comparison results chart...")
            comparison.plot_comparison_results(show_charts=show_charts)
        
        if 'convergence' in chart_types:
            if verbose:
                print("  → Generating convergence analysis chart...")
            comparison.plot_convergence_analysis(separate_charts=separate_charts, show_charts=show_charts)
        
        if 'cumulative' in chart_types:
            if verbose:
                print("  → Generating cumulative learning curves...")
            comparison.plot_cumulative_learning_curves(show_charts=show_charts)
        
        if 'loss' in chart_types:
            if verbose:
                print("  → Generating loss curves...")
            comparison.plot_loss_curves(show_charts=show_charts)
        
        if 'individual' in chart_types:
            if verbose:
                print("  → Generating individual convergence analysis...")
            comparison.plot_individual_convergence_analysis(show_charts=show_charts)
        
        if 'table' in chart_types:
            if verbose:
                print("  → Generating performance table...")
            comparison.create_performance_table_plot(show_charts=show_charts)
            comparison.print_performance_table()
    
    except Exception as e:
        print(f"Error generating charts: {e}")
        return None
    
    return comparison

if __name__ == "__main__":
    sys.exit(main())