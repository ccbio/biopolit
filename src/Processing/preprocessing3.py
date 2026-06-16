import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
import re
import os

# ==================== CONFIGURATION VARIABLES ====================
# File paths in my windows
PROTEIN_MATRIX_PATH = r"C:\Users\17741\Desktop\Yyhome\Project\PROPEL\data\Protein_Matrix_annotation.csv"
LABEL_FILE_PATH = r"C:\Users\17741\Desktop\Yyhome\Project\PROPEL\data\group.xlsx"
SLIDE_DATA_DIR = '/data_group/cunyupeng/xiangzy/CLAM-master/DATA_DIRECTORY/'
OUTPUT_PROTEIN_MATRIX = r"C:\Users\17741\Desktop\Yyhome\Project\PROPEL\data\Processed_Protein_Matrix_50_.csv"
OUTPUT_MERGED_DATA = r"C:\Users\17741\Desktop\Yyhome\Project\PROPEL\data\Protein_Matrix_label_50_.csv"
OUTPUT_CV_SPLITS = r"C:\Users\17741\Desktop\Yyhome\Project\PROPEL\data\protein_only_split_50_5fold.csv"

# Data processing parameters
SAMPLE_COL_PATTERN = r'^x\d+$'  # Regex pattern to match sample columns (x followed by numbers)
NAN_THRESHOLD_RATIO = 0.5  # Keep genes with at least 50% non-NaN values
LOG_TRANSFORM_OFFSET = 1  # Offset for log transformation to avoid log(0)

# Cross-validation parameters
CV_REPEATS = 5  # Number of CV repetitions
CV_FOLDS = 5    # Number of folds per repetition
RANDOM_STATE = 2025  # Random seed for reproducibility
# ================================================================

def process_protein_data():
    """
    Process proteomics data function
    
    Steps:
    1. Load protein matrix data
    2. Filter sample columns using regex pattern
    3. Remove duplicate genes by taking mean of non-NaN values
    4. Filter genes with too many NaN values
    5. Fill remaining NaN values with global minimum
    6. Apply log2 transformation
    
    Returns:
    pandas.DataFrame: Processed protein data with genes as columns and samples as rows
    """
    # Load protein matrix data
    data = pd.read_csv(PROTEIN_MATRIX_PATH)
    print(f"Raw protein matrix shape: {data.shape}")
    print(f"First 5 rows:\n{data.head()}")
    
    # Check for duplicates in first two columns
    dup_col1 = data.iloc[:, 0].duplicated().sum()
    dup_col2 = data.iloc[:, 1].duplicated().sum()
    print(f"Duplicate count in column 1: {dup_col1}")
    print(f"Duplicate count in column 2: {dup_col2}")
    
    # Filter sample columns using regex pattern
    sample_cols = [col for col in data.columns if re.match(SAMPLE_COL_PATTERN, col)]
    print(f"Found {len(sample_cols)} sample columns")
    
    # Ensure 'Gene' column is included and not in sample columns
    if 'Gene' in sample_cols:
        sample_cols.remove('Gene')
    
    # Keep only Gene and sample columns
    columns_to_keep = ['Gene'] + sample_cols
    data = data[columns_to_keep]
    
    # Step 1: Remove duplicate genes by taking mean of non-NaN values
    numeric_cols = data.select_dtypes(include=[np.number]).columns
    gene_grouped = data.groupby('Gene')[numeric_cols].mean()
    
    # Step 2: NaN value processing
    # 2a. Keep genes with at least threshold ratio of non-NaN values
    nan_threshold = len(gene_grouped.columns) * NAN_THRESHOLD_RATIO
    filtered_genes = gene_grouped.dropna(thresh=nan_threshold)
    
    # 2b. Fill remaining NaN values with global minimum
    global_min = np.nanmin(filtered_genes.values)
    filled_data = filtered_genes.fillna(global_min)
    
    #col_med = filled_data.median(axis=0)          
    #log_med = np.log(col_med)
    #cmed = np.exp(log_med - log_med.mean())      

    #normalized = filled_data.div(cmed, axis=1)
    # 2c. Apply log2 transformation with offset
    log_transformed_data = np.log2(filled_data)
    
    print(f"Processed protein matrix shape: {log_transformed_data.shape}")
    return log_transformed_data

def load_and_process_labels():
    """
    Load and process sample labels with three-class classification (G4G3, WNT, SHH)
    
    Returns:
    pandas.DataFrame: Processed labels with sample names as index and three-class label column
    """
    label_data = pd.read_excel(LABEL_FILE_PATH, index_col=0)
    
    # Create three-class classification: G4G3, WNT, SHH
    label_data['three_class'] = label_data['group'].copy()
    label_data['three_class'] = label_data['three_class'].replace({'G3': 'G4G3', 'G4': 'G4G3'})
    
    valid_classes = ['G4G3', 'WNT', 'SHH']
    label_data = label_data[label_data['three_class'].isin(valid_classes)]
    
    print(f"Label data shape: {label_data.shape}")
    print("Three-class label distribution:")
    print(dict(label_data['three_class'].value_counts()))
    
    return label_data

def get_valid_slide_samples():
    """
    Get set of valid slide samples from directory
    
    Returns:
    set: Set of valid sample names in format 'x{number}'
    """
    valid_samples = set()
    for directory_name in os.listdir(SLIDE_DATA_DIR):
        match = re.search(r'\d+', directory_name)
        if match:
            sample_id = f'x{match.group()}'
            valid_samples.add(sample_id)
    return valid_samples

def create_stratified_cv_splits(df, target_columns, repeat=CV_REPEATS, 
                               fold=CV_FOLDS, random_state=RANDOM_STATE):
    """
    Create stratified cross-validation splits for multiple target columns
    
    Parameters:
    df: DataFrame containing the data
    target_columns: list of column names for which to create CV splits
    repeat: number of CV repetitions
    fold: number of folds per repetition
    random_state: random seed
    
    Returns:
    pandas.DataFrame: CV splits for all target columns
    """
    # Start with the target columns
    cv_data = {col: df[col].values for col in target_columns}
    
    # Create splits for each target column and each repetition
    for target_col in target_columns:
        target_values = df[target_col]
        
        for repetition in range(1, repeat + 1):
            skf = StratifiedKFold(n_splits=fold, shuffle=True, 
                                 random_state=random_state + repetition)
            
            fold_counter = 1
            for train_indices, test_indices in skf.split(df, target_values):
                column_name = f'{target_col}_repeat{repetition}_fold{fold_counter}'
                
                # Create split array
                split_array = np.full(len(df), 'train', dtype=object)
                split_array[test_indices] = 'test'
                
                cv_data[column_name] = split_array
                fold_counter += 1
    
    # Create DataFrame from all data at once to avoid fragmentation
    cv_df = pd.DataFrame(cv_data, index=df.index)
    return cv_df

def validate_cv_distribution(cv_df, target_columns):
    """
    Validate cross-validation split distribution for multiple target columns
    
    Parameters:
    cv_df: DataFrame with CV split assignments
    target_columns: list of target variable columns to validate
    """
    print("=" * 60)
    print("Cross-Validation Distribution Validation")
    print("=" * 60)
    
    for target_col in target_columns:
        print(f"\nValidation for {target_col}:")
        print("-" * 40)
        
        target_values = cv_df[target_col]
        cv_columns = [col for col in cv_df.columns if col.startswith(f'{target_col}_repeat')]
        
        if not cv_columns:
            print("No CV columns found for this target!")
            continue
        
        print(f"Total samples: {len(cv_df)}")
        print(f"Class distribution: {dict(target_values.value_counts())}")
        print(f"Total splits: {len(cv_columns)}")
        
        # Validate distribution for each split
        for column in cv_columns[:3]:  # Just show first 3 splits for brevity
            train_count = (cv_df[column] == 'train').sum()
            test_count = (cv_df[column] == 'test').sum()
            
            train_samples = cv_df[column] == 'train'
            test_samples = cv_df[column] == 'test'
            
            train_distribution = target_values[train_samples].value_counts(normalize=True)
            test_distribution = target_values[test_samples].value_counts(normalize=True)
            
            print(f"\n  {column}:")
            print(f"    Training set: {train_count} samples, Test set: {test_count} samples")
            print(f"    Training set class proportions: {dict(train_distribution.round(3))}")
            print(f"    Test set class proportions: {dict(test_distribution.round(3))}")

if __name__ == "__main__":
    # Process protein data
    processed_protein_data = process_protein_data()
    processed_protein_data.columns.name = 'sample'
    processed_protein_data = processed_protein_data.T
    processed_protein_data.to_csv(OUTPUT_PROTEIN_MATRIX)
    print(f"Processed protein data:\n{processed_protein_data.head()}")
    
    # Process labels with three-class classification
    processed_labels = load_and_process_labels()
    print(f"Processed labels:\n{processed_labels.head()}")
    
    # Prepare indices for merging
    processed_protein_data.index = processed_protein_data.index.astype(str)
    processed_labels.index = "x" + processed_labels.index.astype(str)
    
    # Merge protein data with labels
    merged_data = processed_protein_data.join(processed_labels, how='inner')
    print(f"Merged data shape: {merged_data.shape}")
    merged_data.drop(columns=['three_class']).to_csv(OUTPUT_MERGED_DATA)
    class_distribution = merged_data['three_class'].value_counts()
    min_class_count = class_distribution.min()

    
    class_distribution = merged_data['group'].value_counts()

    
    # Define target columns for CV splits - now only the three-class column
    target_columns = ['three_class']
    
    # Create cross-validation splits for the three-class target
    cv_splits = create_stratified_cv_splits(
        df=merged_data,
        target_columns=target_columns
    )
    cv_splits.to_csv(OUTPUT_CV_SPLITS)
    
    print(f"CV splits DataFrame shape: {cv_splits.shape}")
    print(f"CV splits columns: {[col for col in cv_splits.columns if 'repeat' in col][:10]}...")
    
    # Validate CV distributions
    validate_cv_distribution(cv_splits, target_columns)