import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torch.utils.data.dataloader import default_collate
from torchvision import transforms
# If on torchvision v0.15+ with v2, you may need: from torchvision import transforms as T
from PIL import Image
import numpy as np

from elpv_dataset.utils import load_dataset # ensure this comes from your source


class ELPVDataset(Dataset):
    """
    Custom PyTorch Dataset for the ELPV solar cell dataset.
    Converts continuous probability labels to binary classification labels.
    """
    def __init__(self, images, labels, cell_types, transform=None, label_type='binary'):
        """
        Args:
            images (np.array): Array of image data.
            labels (np.array): Array of defect probabilities (0 to 1).
            cell_types (np.array): Array of cell types ('mono' or 'poly').
            transform (callable, optional): Optional transform to be applied on a sample.
            label_type (str): 'binary' for functional/defective or 'multi' for 4-class.
        """
        self.images = images
        self.labels = labels
        self.cell_types = cell_types
        self.transform = transform
        self.label_type = label_type

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # Convert to PIL Image for torchvision transforms
        image = Image.fromarray(self.images[idx]).convert("RGB")

        # Convert continuous probability to discrete class label
        prob = self.labels[idx]
        if self.label_type == 'binary':
            label = 0 if prob == 0 else 1
        elif self.label_type == 'multi':
            if prob == 0:
                label = 0
            elif prob <= 0.4:
                label = 1
            elif prob <= 0.8:
                label = 2
            else:
                label = 3
        else:
            raise ValueError("Invalid label_type specified. Choose 'binary' or 'multi'.")

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.long)


def get_data_loaders(batch_size=32, num_workers=4, validation_split=0.2, test_split=0.1):
    """
    Loads the ELPV dataset and creates training, validation, and test DataLoaders.

    Returns:
        tuple: (train_loader, val_loader, test_loader, num_classes)
    """
    print("Loading ELPV dataset...")
    images, proba, types = load_dataset()
    print(f"Dataset loaded. Total samples: {len(images)}")

    # Define image transformations
    val_test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    from torchvision.transforms import AutoAugment, AutoAugmentPolicy

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        AutoAugment(policy=AutoAugmentPolicy.IMAGENET),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Create the full dataset instance
    num_classes = 2  # binary
    full_dataset = ELPVDataset(images, proba, types, transform=None, label_type='binary')

    # Split the dataset into training, validation, and test sets
    dataset_size = len(full_dataset)
    test_size = int(test_split * dataset_size)
    val_size = int(validation_split * (dataset_size - test_size))
    train_size = dataset_size - val_size - test_size

    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset, [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)  # for reproducibility
    )

    # Assign transforms to dataset splits
    # NOTE: Each split is a Subset with .dataset referencing the same full_dataset
    train_dataset.dataset.transform = train_transform
    val_dataset.dataset.transform = val_test_transform
    test_dataset.dataset.transform = val_test_transform

    print(f"Dataset split: Train={len(train_dataset)}, Validation={len(val_dataset)}, Test={len(test_dataset)}")

    # CutMix setup (torchvision >=0.15 supports transforms.v2; otherwise, skip CutMix)
    try:
        cutmix = transforms.v2.CutMix(num_classes=num_classes, alpha=1.0)
        def collate_fn(batch):
            return cutmix(*default_collate(batch))
    except AttributeError:
        # torchvision is older than v2: do NOT use CutMix transform
        cutmix = None
        def collate_fn(batch):
            return default_collate(batch)

    # DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_fn
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader, test_loader, num_classes
