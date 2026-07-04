"""
Download the Chest CT-Scan Images dataset from Kaggle
and organize it into the project data directory.

Dataset: https://kaggle.com/datasets/mohamedhanyyy/chest-ctscan-images
Classes: adenocarcinoma, large.cell.carcinoma, normal, squamous.cell.carcinoma
Splits:  train, valid, test
"""
import os
import sys
import shutil
from pathlib import Path

# Set Kaggle API key before importing kagglehub
from dotenv import load_dotenv
load_dotenv()

kaggle_key = os.getenv("KAGGLE_KEY", "")
if kaggle_key:
    os.environ["KAGGLE_KEY"] = kaggle_key

import kagglehub
from config import DATA_DIR, KAGGLE_DATASET, CLASS_NAMES


def download_and_organize():
    """Download dataset from Kaggle and set up directory structure."""
    print("=" * 60)
    print("  Downloading Chest CT-Scan Images Dataset")
    print("=" * 60)

    # Download using kagglehub
    print(f"\n📥 Downloading '{KAGGLE_DATASET}' from Kaggle...")
    download_path = kagglehub.dataset_download(KAGGLE_DATASET)
    download_path = Path(download_path)
    print(f"✅ Downloaded to: {download_path}")

    # Find the actual data root (may be nested)
    # The dataset typically has: <path>/Data/train, <path>/Data/valid, <path>/Data/test
    # or directly: <path>/train, <path>/valid, <path>/test
    data_root = None
    for candidate in [download_path, download_path / "Data", download_path / "data"]:
        if (candidate / "train").exists() or (candidate / "Train").exists():
            data_root = candidate
            break

    if data_root is None:
        # Search recursively for a 'train' directory
        for dirpath, dirnames, _ in os.walk(download_path):
            if "train" in [d.lower() for d in dirnames]:
                data_root = Path(dirpath)
                break

    if data_root is None:
        print("❌ Could not find train/valid/test directories in the download.")
        print(f"   Contents of {download_path}:")
        for item in download_path.rglob("*"):
            if item.is_dir():
                print(f"   📁 {item.relative_to(download_path)}")
        sys.exit(1)

    print(f"📂 Found data root: {data_root}")

    # Copy to project data directory
    if DATA_DIR.exists():
        print(f"⚠️  Data directory already exists: {DATA_DIR}")
        print("   Skipping copy. Delete it manually to re-download.")
    else:
        print(f"\n📋 Copying dataset to {DATA_DIR}...")
        shutil.copytree(str(data_root), str(DATA_DIR))
        print("✅ Dataset copied successfully!")

    # Verify structure
    verify_dataset()


def verify_dataset():
    """Verify the dataset directory structure and count images."""
    print("\n" + "=" * 60)
    print("  Dataset Verification")
    print("=" * 60)

    splits = ["train", "valid", "test"]
    # Also check capitalized variants
    split_map = {}
    for split in splits:
        for variant in [split, split.capitalize(), split.upper()]:
            if (DATA_DIR / variant).exists():
                split_map[split] = variant
                break

    if not split_map:
        print("❌ No train/valid/test splits found!")
        print(f"   Contents of {DATA_DIR}:")
        if DATA_DIR.exists():
            for item in DATA_DIR.iterdir():
                print(f"   {'📁' if item.is_dir() else '📄'} {item.name}")
        return False

    total_images = 0
    for split, folder_name in split_map.items():
        split_dir = DATA_DIR / folder_name
        print(f"\n📁 {split.upper()} ({folder_name}/)")

        for class_dir in sorted(split_dir.iterdir()):
            if class_dir.is_dir():
                image_count = len(list(class_dir.glob("*.*")))
                total_images += image_count
                status = "✅" if class_dir.name in CLASS_NAMES else "⚠️ "
                print(f"   {status} {class_dir.name}: {image_count} images")

    print(f"\n📊 Total images: {total_images}")
    print("=" * 60)
    return True


if __name__ == "__main__":
    download_and_organize()
