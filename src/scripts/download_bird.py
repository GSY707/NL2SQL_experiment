import os
import requests
import zipfile
import yaml
from pathlib import Path

def load_path_config():
    # Assuming run from project root or src/scripts
    # Ideally, locate path.yaml relative to this script
    current_dir = Path(__file__).resolve().parent
    project_root = current_dir.parent.parent
    config_path = project_root / 'path.yaml'
    
    if not config_path.exists():
        print(f"Error: Config file not found at {config_path}")
        return None, project_root
        
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config, project_root

def download_file(url, target_path):
    print(f"Starting download: {url} -> {target_path}")
    response = requests.get(url, stream=True)
    response.raise_for_status()
    
    total_size = int(response.headers.get('content-length', 0))
    block_size = 8192
    downloaded = 0
    
    with open(target_path, 'wb') as f:
        for chunk in response.iter_content(chunk_size=block_size):
            f.write(chunk)
            downloaded += len(chunk)
            if total_size > 0:
                percent = (downloaded / total_size) * 100
                print(f"\rProgress: {percent:.1f}%", end='')
    print("\nDownload complete.")

def extract_zip(zip_path, extract_to):
    print(f"Extracting {zip_path} to {extract_to}...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
    print("Extraction complete.")

def main():
    config, project_root = load_path_config()
    if not config:
        return

    bird_conf = config.get('data', {}).get('bird', {})
    
    # Define URLs (Hardcoded for BIRD based on research)
    bird_urls = {
        'train': "https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip",
        'dev': "https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip"
    }
    
    # Setup directories
    files_to_download = [
        ('train', bird_conf.get('train_root', './data/bird/train')),
        ('dev', bird_conf.get('dev_root', './data/bird/dev'))
    ]

    for key, target_dir_str in files_to_download:
        # Resolve target_dir relative to project root if it starts with ./
        if target_dir_str.startswith('./'):
            target_dir = project_root / target_dir_str[2:]
        else:
            target_dir = Path(target_dir_str)
            
        target_dir.mkdir(parents=True, exist_ok=True)
        
        zip_name = f"{key}.zip"
        zip_path = target_dir / zip_name
        
        # Check if already extracted (simple check if json exists)
        json_file = 'train.json' if key == 'train' else 'dev.json'
        if (target_dir / json_file).exists():
            print(f"BIRD {key} set seems to be already present. Skipping.")
            continue
            
        # Download
        try:
            download_file(bird_urls[key], zip_path)
            # Python's zip extraction might not handle the folder structure inside exactly as desired
            # But BIRD zips usually contain a root folder. We extract here.
            extract_zip(zip_path, target_dir)
            
            # Cleanup zip?
            # os.remove(zip_path) 
            # print("Removed zip file.")
            
        except Exception as e:
            print(f"Failed to process BIRD {key} set: {e}")

if __name__ == "__main__":
    # Ensure dependencies are installed
    # pip install requests pyyaml
    main()
