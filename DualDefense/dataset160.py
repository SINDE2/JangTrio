import os
import glob
from torch.utils.data import Dataset, random_split
from PIL import Image

class CustomDataset(Dataset):
    def __init__(self, image_paths, transform=None):
        self.image_paths = image_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        image = Image.open(image_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image

def split_dataset(root_dir, train_split=0.8, val_split=0.1, train_transform=None, test_transform=None):
    """
    Scans a directory for images, splits them into train, validation, and test sets.
    This version is robust and uses glob to find all images in subdirectories.
    """
    # Use glob to reliably find all image files, similar to our check_dataset.py script
    print(f"Scanning for images in '{root_dir}'...")
    extensions = ('*.jpg', '*.jpeg', '*.png')
    all_image_paths = []
    for ext in extensions:
        all_image_paths.extend(glob.glob(os.path.join(root_dir, '**', ext), recursive=True))

    if not all_image_paths:
        # This will now clearly indicate if no images were found
        raise FileNotFoundError(f"No images found in the specified directory: {root_dir}")
    
    print(f"Found a total of {len(all_image_paths)} images.")

    # Determine split sizes
    total_size = len(all_image_paths)
    train_size = int(total_size * train_split)
    val_size = int(total_size * val_split)
    test_size = total_size - train_size - val_size

    # Split the dataset
    # Note: random_split returns subsets, not indices. We need datasets with transforms.
    # A simpler way is to split the list of paths first.
    import random
    random.shuffle(all_image_paths)
    
    train_paths = all_image_paths[:train_size]
    val_paths = all_image_paths[train_size : train_size + val_size]
    test_paths = all_image_paths[train_size + val_size :]

    # Create dataset instances with appropriate transforms
    train_dataset = CustomDataset(train_paths, transform=train_transform)
    val_dataset = CustomDataset(val_paths, transform=test_transform)
    test_dataset = CustomDataset(test_paths, transform=test_transform)
    
    print(f"Dataset split complete: Train={len(train_dataset)}, Val={len(val_dataset)}, Test={len(test_dataset)}")
    
    return train_dataset, val_dataset, test_dataset