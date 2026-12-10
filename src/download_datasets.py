#!/usr/bin/env python3
"""
download_datasets.py - Download and verify HuGaDB and LTMM datasets

HuGaDB: Available via GitHub (CC BY 4.0)
LTMM:   Available via PhysioNet (requires credentialed access)
"""
import os, sys, subprocess, hashlib
from pathlib import Path

ROOT = Path(__file__).parent.parent
DATA_DIR = ROOT / "data"

HUGADB_REPO = "https://github.com/romanchereshnev/HuGaDB.git"

def download_hugadb():
    dest = DATA_DIR / "hugadb"
    if dest.exists() and any(dest.rglob("*.txt")):
        n = len(list(dest.rglob("*.txt")))
        print(f"HuGaDB already exists: {n} txt files")
        return True
    print("Downloading HuGaDB from GitHub...")
    dest.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(["git", "clone", "--depth", "1", HUGADB_REPO, str(dest)],
                       check=True, capture_output=True, text=True)
        n = len(list(dest.rglob("*.txt")))
        print(f"HuGaDB downloaded: {n} txt files")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Failed to download HuGaDB: {e.stderr}")
        return False

def download_ltmm():
    dest = DATA_DIR / "ltmm"
    if dest.exists() and any(dest.rglob("*.hea")):
        n = len(list(dest.rglob("*.hea")))
        print(f"LTMM already exists: {n} records")
        return True
    print("\n" + "="*60)
    print("LTMM requires PhysioNet credentialed access.")
    print("Steps:")
    print("  1. Create account at https://physionet.org/")
    print("  2. Complete CITI training for human subjects research")
    print("  3. Sign the data use agreement for LTMM")
    print("  4. Download using the command below:")
    print(f"     wget -r -N -c -np https://physionet.org/files/ltmm/1.0.0/ -P {dest}")
    print("="*60 + "\n")
    return False

def verify_datasets():
    print("\nDataset Verification:")
    hugadb = DATA_DIR / "hugadb"
    ltmm = DATA_DIR / "ltmm"
    if hugadb.exists():
        txt_files = list(hugadb.rglob("*.txt"))
        print(f"  HuGaDB: {len(txt_files)} txt files")
        if len(txt_files) >= 600:
            print("    Status: OK (expected ~636 files)")
        else:
            print(f"    Warning: Expected ~636 files, found {len(txt_files)}")
    else:
        print("  HuGaDB: NOT FOUND")
    if ltmm.exists():
        hea_files = list(ltmm.rglob("*.hea"))
        print(f"  LTMM: {len(hea_files)} hea records")
        if len(hea_files) >= 25:
            print("    Status: OK (expected ~27 records)")
        else:
            print(f"    Warning: Expected ~27 records, found {len(hea_files)}")
    else:
        print("  LTMM: NOT FOUND")

if __name__ == "__main__":
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("Direction 10 Dataset Downloader")
    print("="*40)
    download_hugadb()
    download_ltmm()
    verify_datasets()
