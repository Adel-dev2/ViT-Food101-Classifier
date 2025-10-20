import torch
import torchvision

from torch import nn


def create_vit_model(num_classes: int = 101, seed: int = 42):
    # Load pre-trained ViT-B/16 weights
    weights = torchvision.models.ViT_B_16_Weights.DEFAULT
    model = torchvision.models.vit_b_16(weights=weights)

    # Freeze all layers in the model
    for param in model.parameters():
        param.requires_grad = False

    # Change classifier head to suit Food-101
    torch.manual_seed(seed)
    model.heads = nn.Sequential(nn.Linear(in_features=768, out_features=num_classes))

    # Define training transforms with TrivialAugment
    train_transforms = transforms.Compose([
        transforms.Resize((224, 224)),  # ViT-B/16 expects 224x224
        transforms.TrivialAugmentWide(),  # Add TrivialAugment for training
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),  # Default ViT normalization
    ])

    # Use default transforms for inference (no augmentation)
    inference_transforms = weights.transforms()

    return model, train_transforms, inference_transforms
