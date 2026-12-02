import os
import shutil
import zipfile
import urllib.request
from pathlib import Path
import tqdm
from huggingface_hub import hf_hub_download

class DownloadProgressBar(tqdm.tqdm):
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)

def download_file(url: str, dest_path: Path):
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 0:
        if dest_path.suffix == ".zip":
            if zipfile.is_zipfile(dest_path):
                print(f"Archive already exists and is valid: {dest_path}")
                return
            else:
                print(f"Existing file {dest_path} is corrupt/incomplete. Re-downloading...")
                dest_path.unlink(missing_ok=True)
        else:
            print(f"File already exists: {dest_path}")
            return

    tmp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
    tmp_path.unlink(missing_ok=True)

    print(f"Downloading {url} to {dest_path}...")
    with DownloadProgressBar(unit="B", unit_scale=True, miniters=1, desc=dest_path.name) as t:
        urllib.request.urlretrieve(url, filename=tmp_path, reporthook=t.update_to)

    tmp_path.replace(dest_path)


def extract_archive(zip_path: Path, extract_to: Path):
    extract_to.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {zip_path} -> {extract_to}...")
    if not zipfile.is_zipfile(zip_path):
        raise zipfile.BadZipFile(f"File {zip_path} is not a valid zip file or is incomplete.")
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(extract_to)
    print(f"Extracted to {extract_to}")

def download_mind_small(raw_dir: Path = Path("data/raw/mind")):
    raw_dir.mkdir(parents=True, exist_ok=True)
    splits = {
        "small_train": ["train/behaviors.tsv", "train/news.tsv"],
        "small_dev": ["dev/behaviors.tsv", "dev/news.tsv"]
    }
    for folder_name, filenames in splits.items():
        target_dir = raw_dir / folder_name
        target_dir.mkdir(parents=True, exist_ok=True)
        for hf_path in filenames:
            dest_file = target_dir / Path(hf_path).name
            if not dest_file.exists() or dest_file.stat().st_size == 0:
                print(f"Downloading {hf_path} from HuggingFace (huyva/MIND-small)...")
                downloaded = hf_hub_download(
                    repo_id="huyva/MIND-small",
                    filename=hf_path,
                    repo_type="dataset"
                )
                shutil.copyfile(downloaded, dest_file)
                print(f"Saved {dest_file}")
            else:
                print(f"{dest_file} already prepared.")

def download_ebnerd_small(raw_dir: Path = Path("data/raw/ebnerd")):
    raw_dir.mkdir(parents=True, exist_ok=True)
    # ebnerd_small.zip contains small/train and small/val
    zip_file = raw_dir / "ebnerd_small.zip"
    small_dir = raw_dir / "small"
    if not (small_dir / "train").exists() or not (small_dir / "val").exists():
        download_file("https://ebnerd-dataset.s3.eu-west-1.amazonaws.com/ebnerd_small.zip", zip_file)
        extract_archive(zip_file, raw_dir)
    else:
        print("EB-NeRD small already prepared.")

    # Pretrained BERT embeddings
    emb_zip = raw_dir / "google_bert_base_multilingual_cased.zip"
    emb_dir = raw_dir / "embeddings"
    if not emb_dir.exists() or not any(emb_dir.iterdir()):
        download_file("https://ebnerd-dataset.s3.eu-west-1.amazonaws.com/artifacts/google_bert_base_multilingual_cased.zip", emb_zip)
        extract_archive(emb_zip, emb_dir)
    else:
        print("EB-NeRD BERT embeddings already prepared.")

def download_ebnerd_large_test(raw_dir: Path = Path("data/raw/ebnerd")):
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_file = raw_dir / "ebnerd_testset.zip"
    testset_dir = raw_dir / "testset"
    if not (testset_dir / "behaviors.parquet").exists():
        download_file("https://ebnerd-dataset.s3.eu-west-1.amazonaws.com/ebnerd_testset.zip", zip_file)
        extract_archive(zip_file, testset_dir)
        # If extracted inside nested subfolders (e.g. testset/ebnerd_testset/test or testset/test), hoist files
        nested_candidates = list(testset_dir.glob("**/behaviors.parquet"))
        if nested_candidates and nested_candidates[0].parent != testset_dir:
            nested_parent = nested_candidates[0].parent
            for item in nested_parent.iterdir():
                dest = testset_dir / item.name
                if not dest.exists():
                    shutil.move(str(item), str(dest))
    else:
        print("EB-NeRD large testset already prepared.")

def download_mind_large_test(raw_dir: Path = Path("data/raw/mind")):
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_file = raw_dir / "MINDlarge_test.zip"
    large_test_dir = raw_dir / "large_test"
    if not (large_test_dir / "behaviors.tsv").exists():
        print("Downloading MINDlarge_test.zip from HuggingFace (yjw1029/MIND)...")
        downloaded = hf_hub_download(
            repo_id="yjw1029/MIND",
            filename="MINDlarge_test.zip",
            repo_type="dataset"
        )
        shutil.copyfile(downloaded, zip_file)
        extract_archive(zip_file, large_test_dir)
        # If extracted inside nested subfolder (e.g. large_test/MINDlarge_test), hoist files
        nested_dir = large_test_dir / "MINDlarge_test"
        if nested_dir.exists() and nested_dir.is_dir():
            for item in nested_dir.iterdir():
                dest = large_test_dir / item.name
                if not dest.exists():
                    shutil.move(str(item), str(dest))
            shutil.rmtree(nested_dir, ignore_errors=True)
    else:
        print("MIND large testset already prepared.")

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Download MIND and EB-NeRD dataset archives for ClickRank")
    parser.add_argument("--include-large-test", action="store_true", help="Download large test sets for Codabench submission")
    parser.add_argument("--dataset", choices=["all", "mind", "ebnerd"], default="all", help="Target dataset to download")
    args = parser.parse_args()

    if args.dataset in ["all", "mind"]:
        print("=== Downloading MIND Small ===")
        download_mind_small()
        if args.include_large_test:
            print("\n=== Downloading MIND Large Testset ===")
            download_mind_large_test()

    if args.dataset in ["all", "ebnerd"]:
        print("\n=== Downloading EB-NeRD Small & BERT Embeddings ===")
        download_ebnerd_small()
        if args.include_large_test:
            print("\n=== Downloading EB-NeRD Large Testset ===")
            download_ebnerd_large_test()

    print("\n=== Data download completed successfully ===")

if __name__ == "__main__":
    main()
