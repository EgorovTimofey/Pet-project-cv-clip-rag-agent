"""
Dataset loading and preparation: reading styles.csv, filtering,
PyTorch Dataset for training the classifier.
"""

import pandas as pd
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

from src.config import (
    STYLES_CSV_PATH,
    IMAGES_DIR,
    IMAGE_SIZE,
    MIN_SAMPLES_PER_CATEGORY,
    IMAGENET_MEAN,
    IMAGENET_STD,
)


def load_and_filter_dataframe():
    """
    Reads styles.csv, keeps only rows with an existing image file,
    and drops categories with too few examples.
    """
    df = pd.read_csv(STYLES_CSV_PATH, on_bad_lines="skip")
    df = df[["id", "articleType"]].dropna()

    df = df[df["id"].apply(_image_exists)]

    category_counts = df["articleType"].value_counts()
    valid_categories = category_counts[category_counts >= MIN_SAMPLES_PER_CATEGORY].index
    df = df[df["articleType"].isin(valid_categories)]

    return df.reset_index(drop=True)


def _image_exists(image_id):
    return (IMAGES_DIR / f"{image_id}.jpg").exists()


def get_transforms(train: bool):
    base = [transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))]
    if train:
        base.append(transforms.RandomHorizontalFlip())
    base += [
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
    return transforms.Compose(base)


class FashionDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = IMAGES_DIR / f"{row['id']}.jpg"

        try:
            image = Image.open(img_path).convert("RGB")
        except (FileNotFoundError, OSError):
            return self.__getitem__((idx + 1) % len(self))

        if self.transform:
            image = self.transform(image)

        return image, row["label"]
