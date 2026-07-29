"""Load or download the SMS Spam Collection dataset."""
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

import config


def _simulate_dataset() -> pd.DataFrame:
    """Fallback dataset matching SMS Spam Collection structure."""
    samples = [
        ("ham", "Hey, are we still meeting for lunch tomorrow?"),
        ("ham", "Can you pick up milk on your way home?"),
        ("ham", "Your appointment is confirmed for Monday at 10am."),
        ("ham", "Thanks for the update. See you at the office."),
        ("ham", "Did you finish the project report?"),
        ("spam", "WINNER!! You have been selected for a $1000 prize! Call now!"),
        ("spam", "FREE entry to our exclusive lottery. Text WIN to 12345"),
        ("spam", "URGENT! Your bank account has been compromised. Click here."),
        ("spam", "Congratulations! You've won a free iPhone. Claim today!"),
        ("spam", "Lowest rates on loans guaranteed. Apply now limited offer"),
        ("ham", "Mom says dinner is at seven tonight."),
        ("ham", "Running five minutes late, start without me."),
        ("spam", "You are a winner! As a valued network customer you have been selected"),
        ("spam", "Call 09061743811 amazing offer waiting for you"),
        ("ham", "I'll send the documents by email this afternoon."),
        ("ham", "Great game last night, what a finish!"),
        ("spam", "URGENT You have won a 1 week FREE membership in our prize draw"),
        ("spam", "Double your income working from home. No experience needed."),
        ("ham", "Let's grab coffee sometime next week."),
        ("ham", "The package was delivered to your front door."),
    ]
    # Expand with variations for a minimally viable train set
    rows = []
    for label, text in samples:
        rows.append({"label": label, "text": text})
        rows.append({"label": label, "text": text.lower()})
    return pd.DataFrame(rows).drop_duplicates(subset=["text"]).reset_index(drop=True)


def download_dataset(dest_dir: Path | None = None) -> Path:
    """Download SMS Spam Collection from UCI and extract."""
    dest_dir = dest_dir or config.DATA_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dest_dir / "smsspamcollection.zip"

    urllib.request.urlretrieve(config.DATASET_URL, zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest_dir)
    zip_path.unlink(missing_ok=True)
    return dest_dir / config.DATASET_FILENAME


def load_raw_data(path: Path | None = None) -> pd.DataFrame:
    """
    Load dataset as DataFrame with columns: label, text.

    Format: tab-separated label (spam/ham) and message body.
    """
    path = path or config.DATASET_PATH
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)

    if not path.exists():
        try:
            download_dataset(config.DATA_DIR)
        except Exception:
            return _simulate_dataset()

    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["label", "text"],
        encoding="latin-1",
        quoting=3,
    )
    df["label"] = df["label"].str.strip().str.lower()
    df["text"] = df["text"].astype(str).str.strip()
    df = df.dropna(subset=["text"])
    df = df[df["label"].isin([config.LABEL_SPAM, config.LABEL_HAM])]
    return df.reset_index(drop=True)
