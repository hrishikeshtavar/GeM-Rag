"""
Data collection script for GeM tender documents.
Since GeM portal may be down, this script supports 3 fallback sources.

Usage:
    python scripts/01_collect_data.py --source local     # use PDFs already in data/raw/
    python scripts/01_collect_data.py --source cppp      # scrape from eprocure.gov.in
    python scripts/01_collect_data.py --source meity     # download from meity.gov.in
"""
import sys
import logging
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

RAW_DIR = Path("data/raw")

MEITY_DOCS = [
    ("https://www.meity.gov.in/writereaddata/files/GFR2017.pdf", "GFR_2017.pdf"),
    ("https://www.meity.gov.in/writereaddata/files/cloud_policy.pdf", "MeitY_Cloud_Policy.pdf"),
]


def collect_local():
    pdfs = list(RAW_DIR.glob("*.pdf"))
    if not pdfs:
        logger.warning(f"No PDFs found in {RAW_DIR}")
        logger.info("Manually place GeM tender PDFs in data/raw/ and rerun with --source local")
        logger.info("You can download tender documents from:")
        logger.info("  1. https://eprocure.gov.in/cppp/  (CPPP portal)")
        logger.info("  2. Individual ministry tender pages (meity.gov.in, nic.in)")
        logger.info("  3. GeM bid documents saved from gem.gov.in when portal is back up")
    else:
        logger.info(f"Found {len(pdfs)} PDFs ready for indexing in {RAW_DIR}")
        for p in pdfs:
            logger.info(f"  {p.name}")


def collect_meity():
    try:
        import requests
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        for url, filename in MEITY_DOCS:
            out_path = RAW_DIR / filename
            if out_path.exists():
                logger.info(f"Already exists: {filename}")
                continue
            logger.info(f"Downloading {filename}...")
            r = requests.get(url, timeout=30)
            if r.status_code == 200:
                out_path.write_bytes(r.content)
                logger.info(f"Saved {filename} ({len(r.content)//1024} KB)")
            else:
                logger.warning(f"Failed to download {filename}: HTTP {r.status_code}")
    except Exception as e:
        logger.error(f"Download failed: {e}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["local", "cppp", "meity"], default="local")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if args.source == "local":
        collect_local()
    elif args.source == "meity":
        collect_meity()
        collect_local()
    elif args.source == "cppp":
        logger.info("CPPP scraping requires manual download from https://eprocure.gov.in/cppp/")
        logger.info("Search for: Custom Software Development, IT Services, NIC, MeitY")
        logger.info("Download bid documents and place in data/raw/")
        collect_local()


if __name__ == "__main__":
    main()
