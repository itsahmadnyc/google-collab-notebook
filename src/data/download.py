"""
Data download utilities for glaucoma detection project.
Downloads SM-13 and Pahud datasets from their respective sources.
"""

import os
import sys
import argparse
import zipfile
import shutil
from pathlib import Path
from typing import Optional
import subprocess

try:
    import gdown
except ImportError:
    print("Error: gdown not installed")
    print("Please install: pip install gdown")
    sys.exit(1)


class DatasetDownloader:
    """Handles downloading of glaucoma datasets."""
    
    def __init__(self, output_dir: str = "data/raw"):
        """
        Initialize the downloader.
        
        Args:
            output_dir: Base directory to save datasets
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def download_sm13(self, output_path: Optional[str] = None) -> Path:
        """
        Download SM-13 dataset from Kaggle.
        
        Args:
            output_path: Custom output path (optional)
            
        Returns:
            Path to downloaded dataset
        """
        if output_path is None:
            output_path = self.output_dir / "sm13"
        else:
            output_path = Path(output_path)
            
        output_path.mkdir(parents=True, exist_ok=True)
        
        print("=" * 80)
        print("Downloading SM-13 Dataset from Kaggle")
        print("=" * 80)
        print(f"Output directory: {output_path}")
        print()
        
        # Check if Kaggle API is configured
        if not self._check_kaggle_auth():
            print("ERROR: Kaggle API not configured!")
            print("Please follow these steps:")
            print("1. Go to https://www.kaggle.com/account")
            print("2. Click 'Create New API Token'")
            print("3. Save kaggle.json to ~/.kaggle/kaggle.json")
            print("4. Run: chmod 600 ~/.kaggle/kaggle.json")
            return None
        
        try:
            # Import Kaggle API only when needed
            try:
                from kaggle.api.kaggle_api_extended import KaggleApi
            except ImportError:
                print("ERROR: Kaggle package not installed!")
                print("Install with: pip install kaggle")
                return None
            
            # Initialize Kaggle API
            api = KaggleApi()
            api.authenticate()
            
            # Download dataset
            dataset_name = "deathtrooper/multichannel-glaucoma-benchmark-dataset"
            print(f"Downloading: {dataset_name}")
            
            api.dataset_download_files(
                dataset_name,
                path=output_path,
                unzip=True,
                quiet=False
            )
            
            print(f"\n✓ SM-13 dataset downloaded successfully to: {output_path}")
            self._verify_dataset(output_path, "SM-13")
            
            return output_path
            
        except Exception as e:
            print(f"\n✗ Error downloading SM-13 dataset: {e}")
            return None
    
    def download_pahud(self, output_path: Optional[str] = None) -> Path:
        """
        Download Pahud/ProfMKD dataset from GitHub.
        
        Args:
            output_path: Custom output path (optional)
            
        Returns:
            Path to downloaded dataset
        """
        if output_path is None:
            output_path = self.output_dir / "pahud"
        else:
            output_path = Path(output_path)
            
        output_path.mkdir(parents=True, exist_ok=True)
        
        print("=" * 80)
        print("Downloading Pahud/ProfMKD Dataset from GitHub")
        print("=" * 80)
        print(f"Output directory: {output_path}")
        print()
        
        try:
            repo_url = "https://github.com/ProfMKD/Glaucoma-dataset.git"
            
            # Check if git is available
            if not shutil.which("git"):
                print("ERROR: Git is not installed!")
                print("Please install git: brew install git (macOS)")
                return None
            
            # Clone repository
            print(f"Cloning repository: {repo_url}")
            subprocess.run(
                ["git", "clone", repo_url, str(output_path)],
                check=True,
                capture_output=True,
                text=True
            )
            
            print(f"\n✓ Pahud dataset downloaded successfully to: {output_path}")
            
            # Extract compressed files
            print("\nExtracting compressed archives...")
            self._extract_pahud_archives(output_path)
            
            self._verify_dataset(output_path, "Pahud")
            
            return output_path
            
        except subprocess.CalledProcessError as e:
            print(f"\n✗ Error cloning repository: {e}")
            print(f"Error output: {e.stderr}")
            
            # Alternative: Download as ZIP
            print("\nTrying alternative download method (ZIP)...")
            return self._download_pahud_zip(output_path)
            
        except Exception as e:
            print(f"\n✗ Error downloading Pahud dataset: {e}")
            return None
    
    def _extract_pahud_archives(self, dataset_path: Path) -> None:
        """
        Extract .7z and .zip archives in Pahud dataset.
        
        Args:
            dataset_path: Path to Pahud dataset
        """
        # Check for p7zip (7z command)
        has_7z = shutil.which("7z") or shutil.which("7za")
        
        if not has_7z:
            print("\n⚠ WARNING: 7z not found! Cannot extract .7z files.")
            print("Install with: brew install p7zip (macOS)")
            print("\nYou can manually extract .7z files later.")
        
        # Extract all .zip files
        zip_files = list(dataset_path.glob("*.zip"))
        for zip_file in zip_files:
            try:
                print(f"  Extracting: {zip_file.name}")
                with zipfile.ZipFile(zip_file, 'r') as zip_ref:
                    zip_ref.extractall(dataset_path)
                print(f"  ✓ Extracted: {zip_file.name}")
            except Exception as e:
                print(f"  ✗ Error extracting {zip_file.name}: {e}")
        
        # Extract all .7z files if 7z is available
        if has_7z:
            seven_z_files = list(dataset_path.glob("*.7z"))
            for seven_z_file in seven_z_files:
                try:
                    print(f"  Extracting: {seven_z_file.name}")
                    cmd = ["7z" if shutil.which("7z") else "7za", "x", str(seven_z_file), f"-o{dataset_path}", "-y"]
                    subprocess.run(cmd, check=True, capture_output=True)
                    print(f"  ✓ Extracted: {seven_z_file.name}")
                except Exception as e:
                    print(f"  ✗ Error extracting {seven_z_file.name}: {e}")
    
    def _download_pahud_zip(self, output_path: Path) -> Optional[Path]:
        """
        Alternative method to download Pahud dataset as ZIP file.
        
        Args:
            output_path: Output directory
            
        Returns:
            Path to downloaded dataset
        """
        try:
            import urllib.request
            
            zip_url = "https://github.com/ProfMKD/Glaucoma-dataset/archive/refs/heads/main.zip"
            zip_path = output_path / "pahud.zip"
            
            print(f"Downloading ZIP: {zip_url}")
            urllib.request.urlretrieve(zip_url, zip_path)
            
            print("Extracting ZIP file...")
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(output_path)
            
            # Clean up
            zip_path.unlink()
            
            print(f"✓ Pahud dataset downloaded successfully to: {output_path}")
            return output_path
            
        except Exception as e:
            print(f"✗ Error downloading ZIP: {e}")
            return None
    
    def _check_kaggle_auth(self) -> bool:
        """
        Check if Kaggle API is properly configured.
        
        Returns:
            True if configured, False otherwise
        """
        kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
        return kaggle_json.exists()
    
    def _verify_dataset(self, path: Path, dataset_name: str):
        """
        Verify that dataset was downloaded correctly.
        
        Args:
            path: Path to dataset directory
            dataset_name: Name of the dataset
        """
        print(f"\nVerifying {dataset_name} dataset...")
        
        # Count files
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
        image_files = []
        
        for ext in image_extensions:
            image_files.extend(list(path.rglob(f"*{ext}")))
            image_files.extend(list(path.rglob(f"*{ext.upper()}")))
        
        print(f"  Found {len(image_files)} image files")
        
        # Check for annotation files
        annotation_files = list(path.rglob("*.json")) + list(path.rglob("*.xml")) + list(path.rglob("*.txt"))
        print(f"  Found {len(annotation_files)} annotation files")
        
        # Directory structure
        subdirs = [d for d in path.iterdir() if d.is_dir()]
        print(f"  Found {len(subdirs)} subdirectories")
        
        if len(image_files) == 0:
            print("  ⚠ WARNING: No image files found!")
        else:
            print(f"  ✓ Dataset verification complete")


def main():
    """Main function for command-line usage."""
    parser = argparse.ArgumentParser(
        description="Download glaucoma detection datasets",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Download SM-13 dataset
  python download.py --dataset sm13
  
  # Download Pahud dataset
  python download.py --dataset pahud
  
  # Download both datasets
  python download.py --dataset all
  
  # Specify custom output directory
  python download.py --dataset sm13 --output /path/to/output
        """
    )
    
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["sm13", "pahud", "all"],
        required=True,
        help="Dataset to download (sm13, pahud, or all)"
    )
    
    parser.add_argument(
        "--output",
        type=str,
        default="data/raw",
        help="Output directory for datasets (default: data/raw)"
    )
    
    args = parser.parse_args()
    
    # Initialize downloader
    downloader = DatasetDownloader(output_dir=args.output)
    
    # Download requested datasets
    if args.dataset in ["sm13", "all"]:
        downloader.download_sm13()
        print()
    
    if args.dataset in ["pahud", "all"]:
        downloader.download_pahud()
        print()
    
    print("=" * 80)
    print("Download process completed!")
    print("=" * 80)


if __name__ == "__main__":
    main()
