"""
Phase 1: Extract Features from Multiple Models for Brain MRI Ensemble System

This script extracts features from 6 pretrained models (frozen weights):
- MobileNetV2
- EfficientNet-B0
- EfficientNet-B3
- ResNet-18
- ResNet-50
- DenseNet-121

Features are extracted for training, testing, and external splits.
All models use frozen ImageNet weights (no fine-tuning).
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import timm
from PIL import Image
from tqdm import tqdm
from typing import Tuple, List, Dict
import albumentations as A
from albumentations.pytorch import ToTensorV2
from pathlib import Path


# Model configurations
MODEL_CONFIGS = {
    'mobilenetv2': {
        'timm_name': 'mobilenetv2_100',
        'feature_dim': 1280,
        'description': 'MobileNetV2 (Baseline)'
    },
    'efficientnet_b0': {
        'timm_name': 'efficientnet_b0',
        'feature_dim': 1280,
        'description': 'EfficientNet-B0'
    },
    'efficientnet_b3': {
        'timm_name': 'efficientnet_b3',
        'feature_dim': 1536,
        'description': 'EfficientNet-B3'
    },
    'resnet18': {
        'timm_name': 'resnet18',
        'feature_dim': 512,
        'description': 'ResNet-18'
    },
    'resnet50': {
        'timm_name': 'resnet50',
        'feature_dim': 2048,
        'description': 'ResNet-50'
    },
    'densenet121': {
        'timm_name': 'densenet121',
        'feature_dim': 1024,
        'description': 'DenseNet-121'
    }
}

# Class names (must match folder names)
CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']


class FeatureExtractionDataset(Dataset):
    """
    Dataset for feature extraction from folder structure.
    """
    
    def __init__(self, data_dir: str, class_names: List[str], transform: A.Compose = None):
        """
        Initialize the dataset.
        
        Args:
            data_dir (str): Path to data directory (e.g., datasets/training/)
            class_names (List[str]): List of class names
            transform (A.Compose): Albumentations transform pipeline
        """
        self.data_dir = Path(data_dir)
        self.class_names = class_names
        self.transform = transform
        
        # Create class to index mapping
        self.class_to_idx = {class_name: idx for idx, class_name in enumerate(class_names)}
        
        # Load samples
        self.samples = self._load_samples()
        
        print(f"  Loaded {len(self.samples)} samples from {data_dir}")
        print(f"  Class distribution: {self._get_class_distribution()}")
    
    def _load_samples(self) -> List[Tuple[str, int]]:
        """
        Load all samples from the data directory.
        
        Returns:
            List[Tuple[str, int]]: List of (image_path, class_index) tuples
        """
        samples = []
        
        for class_name in self.class_names:
            class_dir = self.data_dir / class_name
            
            if not class_dir.exists():
                print(f"  Warning: Class directory {class_dir} does not exist, skipping...")
                continue
            
            class_idx = self.class_to_idx[class_name]
            
            # Get all image files
            image_files = list(class_dir.glob('*.jpg')) + list(class_dir.glob('*.jpeg')) + \
                         list(class_dir.glob('*.png')) + list(class_dir.glob('*.bmp'))
            
            for image_file in image_files:
                samples.append((str(image_file), class_idx))
        
        return samples
    
    def _get_class_distribution(self) -> Dict[str, int]:
        """Get class distribution."""
        distribution = {class_name: 0 for class_name in self.class_names}
        for _, class_idx in self.samples:
            class_name = self.class_names[class_idx]
            distribution[class_name] += 1
        return distribution
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """Get a sample from the dataset."""
        image_path, label = self.samples[idx]
        
        # Load image
        image = Image.open(image_path).convert('RGB')
        image = np.array(image)
        
        # Apply transforms
        if self.transform:
            transformed = self.transform(image=image)
            image = transformed['image']
        else:
            # Fallback transform
            transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
            image = transform(image)
        
        return image, label


def get_preprocessing_transforms() -> A.Compose:
    """
    Get preprocessing transforms for feature extraction.
    Same preprocessing for all models.
    """
    transform = A.Compose([
        A.Resize(height=224, width=224),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        ToTensorV2()
    ])
    
    return transform


def create_model(model_name: str) -> nn.Module:
    """
    Create a model for feature extraction (frozen weights).
    
    Args:
        model_name (str): Model name from MODEL_CONFIGS
        
    Returns:
        nn.Module: Model without classifier (feature extractor only)
    """
    config = MODEL_CONFIGS[model_name]
    timm_name = config['timm_name']
    
    # Create model with no classifier for feature extraction
    model = timm.create_model(
        timm_name,
        pretrained=True,
        num_classes=0,  # Remove classifier
        global_pool='avg'  # Global average pooling for embeddings
    )
    
    # Freeze all weights (no fine-tuning)
    for param in model.parameters():
        param.requires_grad = False
    
    # Set to evaluation mode
    model.eval()
    
    print(f"  Created {config['description']}")
    print(f"    - Architecture: {timm_name}")
    print(f"    - Feature dimension: {config['feature_dim']}")
    print(f"    - Weights: Frozen (ImageNet pretrained)")
    
    return model


def extract_features(model: nn.Module, 
                    dataloader: DataLoader, 
                    device: torch.device,
                    split_name: str,
                    model_name: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract features from a model for a given dataloader.
    
    Args:
        model (nn.Module): Model to extract features from
        dataloader (DataLoader): Data loader for the split
        device (torch.device): Device to run inference on
        split_name (str): Name of the split (for logging)
        model_name (str): Name of the model (for logging)
        
    Returns:
        Tuple[np.ndarray, np.ndarray]: (features, labels)
    """
    features_list = []
    labels_list = []
    
    model = model.to(device)
    
    print(f"\n  Extracting {model_name} features for {split_name} split...")
    
    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(tqdm(dataloader, desc=f"    {model_name} {split_name}")):
            images = images.to(device)
            
            # Extract features
            features = model(images)
            
            # Move to CPU and convert to numpy
            features_np = features.cpu().numpy()
            labels_np = labels.numpy()
            
            features_list.append(features_np)
            labels_list.append(labels_np)
    
    # Concatenate all batches
    X = np.concatenate(features_list, axis=0)
    y = np.concatenate(labels_list, axis=0)
    
    print(f"    Extracted {X.shape[0]} samples")
    print(f"    Feature dimension: {X.shape[1]}")
    print(f"    Labels shape: {y.shape}")
    
    return X, y


def save_features(X: np.ndarray, y: np.ndarray, split_name: str, output_dir: Path) -> None:
    """
    Save features and labels to .npy files.
    
    Args:
        X (np.ndarray): Feature matrix
        y (np.ndarray): Label vector
        split_name (str): Name of the split
        output_dir (Path): Output directory
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    X_path = output_dir / f"{split_name}_X.npy"
    y_path = output_dir / f"{split_name}_y.npy"
    
    np.save(X_path, X)
    np.save(y_path, y)
    
    file_size_mb = X_path.stat().st_size / (1024 * 1024)
    print(f"    Saved features: {X_path} ({file_size_mb:.1f} MB)")
    print(f"    Saved labels: {y_path}")


def process_split(model: nn.Module,
                 model_name: str,
                 split_name: str,
                 data_dir: Path,
                 output_dir: Path,
                 device: torch.device,
                 batch_size: int = 32) -> None:
    """
    Process a single split for a single model.
    
    Args:
        model: Model to use for feature extraction
        model_name: Name of the model
        split_name: Name of the split (training/testing/external)
        data_dir: Directory containing the split data
        output_dir: Directory to save features
        device: Device to run inference on
        batch_size: Batch size for data loading
    """
    # Create dataset
    transform = get_preprocessing_transforms()
    dataset = FeatureExtractionDataset(
        data_dir=str(data_dir),
        class_names=CLASS_NAMES,
        transform=transform
    )
    
    if len(dataset) == 0:
        print(f"  Warning: No samples found in {data_dir}, skipping...")
        return
    
    # Create data loader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,  # No need to shuffle for feature extraction
        num_workers=2,
        pin_memory=True if device.type == 'cuda' else False
    )
    
    # Extract features
    X, y = extract_features(model, dataloader, device, split_name, model_name)
    
    # Save features
    save_features(X, y, split_name, output_dir)


def main():
    """
    Main function to extract features from all models for all splits.
    """
    print("=" * 70)
    print("Phase 1: Multi-Model Feature Extraction")
    print("=" * 70)
    print("\nExtracting features from 6 pretrained models (frozen weights)")
    print("Models: MobileNetV2, EfficientNet-B0, EfficientNet-B3, ResNet-18, ResNet-50, DenseNet-121\n")
    
    # Setup paths
    base_dir = Path(__file__).parent.parent
    datasets_dir = base_dir / "datasets"
    features_dir = base_dir / "features"
    
    # Check if datasets exist (try both 'datasets' and 'dataset')
    if (base_dir / "datasets").exists():
        datasets_dir = base_dir / "datasets"
    elif (base_dir / "dataset").exists():
        datasets_dir = base_dir / "dataset"
    else:
        print(f"Error: No datasets directory found!")
        return
    
    training_dir = datasets_dir / "training"
    testing_dir = datasets_dir / "testing"
    external_dir = datasets_dir / "external"
    
    splits_to_process = []
    if training_dir.exists():
        splits_to_process.append(('training', training_dir))
    if testing_dir.exists():
        splits_to_process.append(('testing', testing_dir))
    if external_dir.exists():
        splits_to_process.append(('external', external_dir))
    
    if not splits_to_process:
        print("Error: No dataset splits found!")
        print(f"Expected directories: {datasets_dir}/training, {datasets_dir}/testing, {datasets_dir}/external")
        return
    
    print(f"Found {len(splits_to_process)} split(s) to process:")
    for split_name, split_dir in splits_to_process:
        print(f"  - {split_name}: {split_dir}")
    
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nUsing device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Get preprocessing transforms
    transform = get_preprocessing_transforms()
    
    # Process each model
    print("\n" + "=" * 70)
    print("Processing Models")
    print("=" * 70)
    
    for model_name in MODEL_CONFIGS.keys():
        print(f"\n--- {MODEL_CONFIGS[model_name]['description']} ---")
        
        # Create model
        model = create_model(model_name)
        
        # Create output directory for this model
        model_output_dir = features_dir / model_name
        model_output_dir.mkdir(parents=True, exist_ok=True)
        
        # Process each split
        for split_name, split_dir in splits_to_process:
            process_split(
                model=model,
                model_name=model_name,
                split_name=split_name,
                data_dir=split_dir,
                output_dir=model_output_dir,
                device=device,
                batch_size=32
            )
        
        # Clear model from memory
        del model
        torch.cuda.empty_cache() if device.type == 'cuda' else None
    
    # Save class mapping
    labels_info = {
        'class_names': CLASS_NAMES,
        'class_to_label': {class_name: idx for idx, class_name in enumerate(CLASS_NAMES)},
        'num_classes': len(CLASS_NAMES)
    }
    
    labels_path = features_dir / "labels.json"
    with open(labels_path, 'w') as f:
        json.dump(labels_info, f, indent=2)
    
    print(f"\nSaved class mapping to: {labels_path}")
    
    # Final summary
    print("\n" + "=" * 70)
    print("Feature Extraction Complete")
    print("=" * 70)
    print(f"\nFeatures saved to: {features_dir}")
    
    # List all created files
    print("\nCreated feature files:")
    for model_name in MODEL_CONFIGS.keys():
        model_dir = features_dir / model_name
        if model_dir.exists():
            print(f"\n  {model_name}/")
            for file in sorted(model_dir.glob("*.npy")):
                file_size = file.stat().st_size / (1024 * 1024)  # MB
                print(f"    {file.name} ({file_size:.1f} MB)")
    
    print("\n" + "=" * 70)
    print("Ready for Phase 2: Feature Combination")
    print("=" * 70)


if __name__ == "__main__":
    main()

