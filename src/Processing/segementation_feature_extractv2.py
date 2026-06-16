import os
import sys
sys.path.append("/data_group/cunyupeng/xiangzy/Yy/PROPEL")
import torch
import time
import re
from PIL import Image
from Toolkits.trident import OpenSlideWSI
from Toolkits.trident.segmentation_models import segmentation_model_factory
from Toolkits.trident.patch_encoder_models import encoder_factory

# ==================== CONFIGURATION VARIABLES ====================
# System and device configuration
sys.path.append("/data_group/cunyupeng/xiangzy/Yy/PROPEL")
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

# WSI processing parameters
TARGET_MAGNIFICATION = 20  # Target magnification level under microscope
PATCH_SIZE = 256  # Size of image patches in pixels (options: 256, 128, 64)
BATCH_LIMIT = 256  # Maximum number of samples per batch to limit memory usage

# Encoder configurations
ENCODER_CONFIGS = [
    {
        "name": "resnet50",
        "weights_path": "/data_group/cunyupeng/xiangzy/Yy/PROPEL/check_points/Resnet50.bin"
    },
    {
        "name": "uni_v2", 
        "weights_path": "/data_group/cunyupeng/xiangzy/Yy/PROPEL/check_points/Uni-2.bin"
    },
    # {
    #     "name": "conch_v15",
    #     "weights_path": "/data_group/cunyupeng/xiangzy/Yy/PROPEL/check_points/Conch-15.bin"
    # },
]

# Directory paths
LOCAL_WSI_DIR = "/data_group/cunyupeng/xiangzy/CLAM-master/DATA_DIRECTORY/"
BASE_OUTPUT_DIR = "/data_group/cunyupeng/xiangzy/Yy/PROPEL/data/Feature/MB"
OUTPUT_DIR = os.path.join(BASE_OUTPUT_DIR, f"Feature_{PATCH_SIZE}_{TARGET_MAGNIFICATION}x")

# Subdirectory names
VISUALIZATION_DIR = "visualization"
COORDS_DIR = "coords"
FEATURES_PREFIX = "features"
# ================================================================

def create_output_directories():
    """Create all necessary output directories"""
    directories_to_create = [
        OUTPUT_DIR,
        os.path.join(OUTPUT_DIR, VISUALIZATION_DIR),
        os.path.join(OUTPUT_DIR, COORDS_DIR)
    ]
    
    # Create feature directories for each encoder
    for encoder_config in ENCODER_CONFIGS:
        encoder_name = encoder_config["name"]
        feature_dir = os.path.join(OUTPUT_DIR, f"{FEATURES_PREFIX}_{encoder_name}")
        directories_to_create.append(feature_dir)
    
    # Create all directories
    for directory in directories_to_create:
        os.makedirs(directory, exist_ok=True)
    
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Using device: {DEVICE}")

def extract_digits_from_filename(filename):
    """
    Extract all digits from filename and concatenate into string
    
    Parameters:
    filename (str): Input filename
    
    Returns:
    str: Concatenated digits from filename
    """
    digits = re.findall(r'\d+', filename)
    return ''.join(digits)

def find_unprocessed_files(processed_directories, source_directory):
    """
    Find files in source directory that haven't been processed in any of the processed directories
    
    Parameters:
    processed_directories (list): List of directories containing processed files
    source_directory (str): Directory containing source WSI files
    
    Returns:
    list: List of unprocessed WSI filenames
    """
    print(f"Source directory file count: {len(os.listdir(source_directory))}")
    
    # Get all processed file identifiers (from all encoder directories)
    processed_identifiers = set()
    for processed_dir in processed_directories:
        if os.path.exists(processed_dir):
            for file in os.listdir(processed_dir):
                file_path = os.path.join(processed_dir, file)
                if os.path.isfile(file_path):
                    file_identifier = extract_digits_from_filename(os.path.splitext(file)[0])
                    processed_identifiers.add(file_identifier)
    
    # Get source file identifiers
    source_identifiers = set()
    for file in os.listdir(source_directory):
        file_path = os.path.join(source_directory, file)
        if os.path.isfile(file_path) and file.endswith('.svs'):
            file_identifier = extract_digits_from_filename(os.path.splitext(file)[0])
            source_identifiers.add(file_identifier)
    
    # Find unprocessed identifiers
    unprocessed_identifiers = source_identifiers - processed_identifiers
    
    # Return full filenames of unprocessed files
    unprocessed_files = []
    for file in os.listdir(source_directory):
        if file.endswith('.svs'):
            file_identifier = extract_digits_from_filename(os.path.splitext(file)[0])
            if file_identifier in unprocessed_identifiers:
                unprocessed_files.append(file)
    
    return unprocessed_files

def process_single_wsi_file(wsi_filename):
    """
    Process a single Whole Slide Image (WSI) file through complete pipeline
    
    Parameters:
    wsi_filename (str): Name of WSI file to process
    
    Returns:
    bool: True if processing successful, False otherwise
    """
    print(f"\nProcessing WSI: {wsi_filename}")
    
    # Construct full file path
    wsi_path = os.path.join(LOCAL_WSI_DIR, wsi_filename)
    
    try:
        # Initialize slide object
        slide = OpenSlideWSI(slide_path=wsi_path, lazy_init=False)
        
        # Step 1: Tissue segmentation
        print("Running tissue segmentation...")
        segmentation_model = segmentation_model_factory("hest")
        slide.segment_tissue(
            segmentation_model=segmentation_model, 
            target_mag=TARGET_MAGNIFICATION, 
            job_dir=OUTPUT_DIR, 
            device=DEVICE
        )
        
        # Step 2: Extract tissue coordinates
        print("Extracting tissue coordinates...")
        coords_path = slide.extract_tissue_coords(
            target_mag=TARGET_MAGNIFICATION,
            patch_size=PATCH_SIZE,
            save_coords=os.path.join(OUTPUT_DIR, COORDS_DIR)
        )
        
        # Step 3: Visualization
        print("Visualizing coordinates...")
        slide.visualize_coords(
            coords_path=coords_path,
            save_patch_viz=os.path.join(OUTPUT_DIR, VISUALIZATION_DIR)
        )
        
        # Step 4: Extract features using multiple encoders
        for encoder_config in ENCODER_CONFIGS:
            encoder_name = encoder_config["name"]
            weights_path = encoder_config["weights_path"]
            
            print(f"Extracting features using {encoder_name}...")
            
            # Initialize encoder
            encoder = encoder_factory(encoder_name, weights_path=weights_path)
            encoder.eval()
            encoder.to(DEVICE)
            
            # Extract features
            features_directory = os.path.join(OUTPUT_DIR, f"{FEATURES_PREFIX}_{encoder_name}")
            slide.extract_patch_features(
                patch_encoder=encoder,
                coords_path=coords_path,
                save_features=features_directory,
                device=DEVICE,
                batch_limit=BATCH_LIMIT
            )
            print(f"Features extracted with {encoder_name} successfully!")
        
        return True
        
    except Exception as error:
        print(f"Error processing {wsi_filename}: {str(error)}")
        import traceback
        traceback.print_exc()
        return False

# Main execution
if __name__ == "__main__":
    print("Starting WSI processing pipeline...")
    start_time = time.time()
    
    # Create output directories
    create_output_directories()
    
    # Find files to process (check all encoder directories)
    processed_directories = [
        os.path.join(OUTPUT_DIR, f"{FEATURES_PREFIX}_{encoder_config['name']}") 
        for encoder_config in ENCODER_CONFIGS
    ]
    
    unprocessed_files = find_unprocessed_files(processed_directories, LOCAL_WSI_DIR)
    
    print(f"Found {len(unprocessed_files)} unprocessed WSI files")
    print("File list:", unprocessed_files)
    
    # Process each file
    successful_processing_count = 0
    for wsi_file in unprocessed_files:
        if process_single_wsi_file(wsi_file):
            successful_processing_count += 1
    
    # Calculate execution time
    end_time = time.time()
    total_execution_time = end_time - start_time
    
    print(f"\nProcessing completed! Successfully processed {successful_processing_count}/{len(unprocessed_files)} files")
    print(f"Total execution time: {total_execution_time:.2f} seconds")
    print("Pipeline execution finished -------------------------------------------")