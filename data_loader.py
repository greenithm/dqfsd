import pandas as pd
import os
from pathlib import Path


def load_aemo_data(file_path):
    """Load AEMO QLD price and demand data"""
    return pd.read_csv(file_path)


def process_aemo_data(df):
    """Process AEMO data to required format"""
    # Convert SETTLEMENTDATE to datetime
    df['datetime'] = pd.to_datetime(df['SETTLEMENTDATE'])
    
    # Extract month
    df['month'] = df['datetime'].dt.month
    
    # Calculate 5-minute interval (1-288 for each day)
    df['interval'] = (df['datetime'].dt.hour * 12 + df['datetime'].dt.minute // 5) + 1
    
    # Rename columns and convert RRP to price per kWh
    df_processed = pd.DataFrame({
        'datetime': df['datetime'],
        'month': df['month'], 
        'interval': df['interval'],
        'demand': df['TOTALDEMAND'],
        'price': df['RRP'] / 1000  # Convert RRP to price per kWh
    })
    
    return df_processed


def get_month_files(year_month_list):
    """Generate file names for given year-month list"""
    files = []
    for year_month in year_month_list:
        files.append(f'PRICE_AND_DEMAND_{year_month}_QLD1.csv')
    return files


def create_demo_dataset(month='202401'):
    """Create demo dataset for a specific month"""
    data_dir = Path('aemo/qld')
    output_dir = Path('data')
    output_dir.mkdir(exist_ok=True)
    
    demo_file = f'PRICE_AND_DEMAND_{month}_QLD1.csv'
    file_path = data_dir / demo_file
    
    if not file_path.exists():
        print(f"Demo file not found: {demo_file}")
        return None
    
    print(f"Processing demo file: {demo_file}")
    df = load_aemo_data(file_path)
    demo_dataset = process_aemo_data(df)
    
    # Save demo dataset
    output_file = output_dir / f'demo_dataset_{month}.csv'
    demo_dataset.to_csv(output_file, index=False)
    print(f"Demo dataset saved: {output_file} with {len(demo_dataset)} rows")
    
    return demo_dataset


def create_training_testing_datasets(training_months=None, testing_months=None):
    """Create training and testing datasets from AEMO QLD data with configurable month ranges"""
    data_dir = Path('aemo/qld')
    
    # Default training data: 202401-202406
    if training_months is None:
        training_months = ['202401', '202402', '202403', '202404', '202405', '202406']
    
    # Default testing data: 202407-202506  
    if testing_months is None:
        testing_months = ['202407', '202408', '202409', '202410', '202411', '202412',
                         '202501', '202502', '202503', '202504', '202505', '202506']
    
    training_files = get_month_files(training_months)
    testing_files = get_month_files(testing_months)
    
    # Process training data
    training_data = []
    for file in training_files:
        file_path = data_dir / file
        if file_path.exists():
            print(f"Processing training file: {file}")
            df = load_aemo_data(file_path)
            processed_df = process_aemo_data(df)
            training_data.append(processed_df)
    
    # Combine training data
    training_dataset = pd.concat(training_data, ignore_index=True)
    
    # Process testing data  
    testing_data = []
    for file in testing_files:
        file_path = data_dir / file
        if file_path.exists():
            print(f"Processing testing file: {file}")
            df = load_aemo_data(file_path)
            processed_df = process_aemo_data(df)
            testing_data.append(processed_df)
    
    # Combine testing data
    testing_dataset = pd.concat(testing_data, ignore_index=True)
    
    # Create output directory
    output_dir = Path('data')
    output_dir.mkdir(exist_ok=True)
    
    # Save datasets
    training_file = output_dir / 'training_dataset.csv'
    testing_file = output_dir / 'testing_dataset.csv'
    training_dataset.to_csv(training_file, index=False)
    testing_dataset.to_csv(testing_file, index=False)
    
    print(f"Training dataset saved: {training_file} with {len(training_dataset)} rows")
    print(f"Testing dataset saved: {testing_file} with {len(testing_dataset)} rows")
    
    return training_dataset, testing_dataset


def run(mode='default', **kwargs):
    """Main function to create datasets
    
    Args:
        mode: 'default', 'demo', or 'custom'
        **kwargs: Additional parameters based on mode
            For demo mode: month (e.g., '202401')
            For custom mode: training_months, testing_months (lists)
    """
    if mode == 'demo':
        month = kwargs.get('month', '202401')
        print(f'Creating demo dataset for {month}...')
        create_demo_dataset(month)
    elif mode == 'custom':
        training_months = kwargs.get('training_months')
        testing_months = kwargs.get('testing_months')
        print('Creating custom training and testing datasets...')
        create_training_testing_datasets(training_months, testing_months)
    else:  # default mode
        print('Creating AEMO QLD training and testing datasets...')
        create_training_testing_datasets()
    print('Done!')


def create_demo(month='202401'):
    """Convenience function to create demo dataset"""
    return create_demo_dataset(month)


def create_custom(training_months, testing_months):
    """Convenience function to create custom datasets"""
    return create_training_testing_datasets(training_months, testing_months)


if __name__ == "__main__":
    run()