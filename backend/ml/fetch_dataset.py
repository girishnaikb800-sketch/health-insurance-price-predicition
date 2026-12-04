"""
Optional helper to download the public Medical Cost Personal Dataset (insurance.csv).
If offline, a realistic synthetic dataset matching the exact schema
(age, sex, bmi, children, smoker, region, charges) is already bundled at ml/insurance.csv.
"""
import os
import urllib.request

DATASET_URL = (
    "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/"
    "master/insurance.csv"
)
TARGET_PATH = os.path.join(os.path.dirname(__file__), "insurance.csv")


def fetch_dataset():
    print(f"Downloading dataset from {DATASET_URL} ...")
    urllib.request.urlretrieve(DATASET_URL, TARGET_PATH)
    print(f"Saved dataset to {TARGET_PATH}")


if __name__ == "__main__":
    fetch_dataset()
