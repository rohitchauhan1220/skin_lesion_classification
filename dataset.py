import os
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import transforms

# Dataset paths
DATASET_DIR = "dataset"
IMAGE_DIR1 = os.path.join(DATASET_DIR, "HAM10000_images_part_1")
IMAGE_DIR2 = os.path.join(DATASET_DIR, "HAM10000_images_part_2")
METADATA_PATH = os.path.join(DATASET_DIR, "HAM10000_metadata.csv")

# Read metadata
metadata = pd.read_csv(METADATA_PATH)

# Find image location
def get_image_path(image_id):
    img1 = os.path.join(IMAGE_DIR1, image_id + ".jpg")
    if os.path.exists(img1):
        return img1

    img2 = os.path.join(IMAGE_DIR2, image_id + ".jpg")
    return img2

metadata["path"] = metadata["image_id"].apply(get_image_path)

# Convert 7 classes to 2 classes
malignant = ["mel", "bcc", "akiec"]

metadata["label"] = metadata["dx"].apply(
    lambda x: 1 if x in malignant else 0
)

# Split dataset
train_df, test_df = train_test_split(
    metadata,
    test_size=0.2,
    random_state=42,
    stratify=metadata["label"]
)

# =====================================================
# FAST TRAINING MODE
# Use only 10% of the dataset
# =====================================================

train_df = train_df.sample(
    frac=0.10,
    random_state=42
).reset_index(drop=True)

test_df = test_df.sample(
    frac=0.10,
    random_state=42
).reset_index(drop=True)

print(f"Training Images : {len(train_df)}")
print(f"Testing Images  : {len(test_df)}")


# Image transforms
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.ToTensor()
])

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# Dataset class
class SkinDataset(Dataset):

    def __init__(self, dataframe, transform):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        image = Image.open(
            self.df.loc[index, "path"]
        ).convert("RGB")

        image = self.transform(image)

        label = self.df.loc[index, "label"]

        return image, label
