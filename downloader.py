import os
import re
import zipfile
from kaggle.api.kaggle_api_extended import KaggleApi

DATASET_NAME = "iamommpatel/physiobank-database-sleep-edfx-cassette"
TARGET_DIR = "d:/articles/sleep cls/DeepSleepNet/sleep_edf_20"
os.makedirs(TARGET_DIR, exist_ok=True)

api = KaggleApi()
api.authenticate()

print("Fetching full dataset metadata from Kaggle...")
# Fetch up to 1000 files to bypass the default 20-file limit
response = api.dataset_list_files(DATASET_NAME, page_size=1000)
file_objects = response.files

# Target subjects SC400 to SC419 (20 subjects used in DeepSleepNet)
pattern = re.compile(r"SC4(0[0-9]|1[0-9])[1-2].*\.edf$", re.IGNORECASE)

target_files = []
for f in file_objects:
    full_path = str(f.name if hasattr(f, "name") else f)
    base_name = os.path.basename(full_path)
    if pattern.search(base_name):
        target_files.append((full_path, base_name))

print(f"Found {len(target_files)} target files matching DeepSleepNet specification.")

for idx, (remote_path, base_name) in enumerate(target_files, start=1):
    raw_edf_path = os.path.join(TARGET_DIR, base_name)
    zip_path = os.path.join(TARGET_DIR, f"{base_name}.zip")
    
    # 1. Skip if already downloaded and extracted
    if os.path.exists(raw_edf_path):
        print(f"[{idx}/{len(target_files)}] Skipping (already exists): {base_name}")
        continue
        
    print(f"[{idx}/{len(target_files)}] Downloading: {base_name}")
    api.dataset_download_file(
        DATASET_NAME,
        file_name=remote_path,
        path=TARGET_DIR,
        force=False,
        quiet=False
    )
    
    # 2. Extract zip if Kaggle compressed the .edf
    if os.path.exists(zip_path):
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(TARGET_DIR)
        os.remove(zip_path)

print("\nDownload and decompression complete. All files ready for preprocessing.")