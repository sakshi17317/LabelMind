
from pathlib import Path
import urllib.request
import tarfile
import sys

DATA_DIR = Path("data/datasets/VOC2012")
DATA_DIR.mkdir(parents=True, exist_ok=True)

url = "http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar"
archive = DATA_DIR / "VOCtrainval_11-May-2012.tar"

def progress(block_num, block_size, total_size):
    downloaded = block_num * block_size

    if total_size > 0:
        percent = min(downloaded / total_size * 100, 100)
        downloaded_mb = downloaded / (1024 * 1024)
        total_mb = total_size / (1024 * 1024)

        sys.stdout.write(
            f"\rDownloading: {percent:.1f}% "
            f"({downloaded_mb:.1f}/{total_mb:.1f} MB)"
        )
        sys.stdout.flush()

if not archive.exists():
    print("Downloading PASCAL VOC 2012...")
    urllib.request.urlretrieve(url, archive, progress)
    print("\nDownload complete!")

print("Extracting dataset...")
with tarfile.open(archive) as tar:
    tar.extractall(DATA_DIR)

print("Extraction complete!")

voc_root = DATA_DIR / "VOCdevkit" / "VOC2012"
print("Images:", len(list((voc_root / "JPEGImages").glob("*.jpg"))))
print("Annotations:", len(list((voc_root / "Annotations").glob("*.xml"))))
