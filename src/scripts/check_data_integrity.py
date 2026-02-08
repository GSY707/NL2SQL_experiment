import os
import yaml
from pathlib import Path
import sys

def load_config():
    # Assuming run from project root
    config_path = Path('path.yaml')
    if not config_path.exists():
        # Try finding it relative to script if run from scripts dir
        config_path = Path(__file__).parent.parent.parent / 'path.yaml'
        
    if not config_path.exists():
        print(f"❌ Critical: Config file not found at {config_path}")
        sys.exit(1)
        
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def check_path(path_str, description, project_root):
    if not path_str:
        return "SKIPPED", f"{description} (Not defined)"
        
    # Handle relative paths from config
    if path_str.startswith('./'):
        full_path = project_root / path_str[2:]
    else:
        full_path = Path(path_str)
        
    if full_path.exists():
        if full_path.is_dir():
            # For databases, check if it's not empty
            if any(full_path.iterdir()):
                 return "OK", f"{description}: {path_str} (Found)"
            else:
                 return "WARNING", f"{description}: {path_str} (Directory exists but is empty)"
        return "OK", f"{description}: {path_str} (Found)"
    else:
        return "MISSING", f"{description}: {path_str} (Not found)"

def main():
    config = load_config()
    data_conf = config.get('data', {})
    project_root = Path.cwd()
    
    print(f"Checking data integrity in: {project_root}")
    print("-" * 50)
    
    overall_status = True
    
    datasets = {
        'spider': ['train', 'dev', 'tables', 'database'],
        'spider2': ['lite'], # Snow is optional usually
        'bird': ['dev_json', 'dev_db'], # Train is optional if only for evaluation
        'cosql': ['train', 'dev', 'tables', 'database']
    }
    
    for dataset_name, keys in datasets.items():
        print(f"\n[{dataset_name.upper()}]")
        ds_conf = data_conf.get(dataset_name, {})
        
        # Check root
        root_status, root_msg = check_path(ds_conf.get('root'), "Root", project_root)
        print(f"[{root_status}] {root_msg}")
        
        if root_status == "MISSING":
            overall_status = False
            continue
            
        for key in keys:
            path_val = ds_conf.get(key)
            status, msg = check_path(path_val, key, project_root)
            print(f"[{status}] {msg}")
            if status == "MISSING":
                overall_status = False
    
    print("-" * 50)
    if overall_status:
        print("✅ All required data files appear to be present.")
        sys.exit(0)
    else:
        print("❌ Some files are missing. Please check the logs above.")
        sys.exit(1)

if __name__ == "__main__":
    main()
