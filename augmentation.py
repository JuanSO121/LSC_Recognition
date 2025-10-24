"""
Sistema de Reconocimiento LSC - Data Augmentation
Transformaciones picklables para DataLoader
"""

import torch
from torchvision import transforms


# ============================================================================
# FUNCIONES TOP-LEVEL (PICKLABLES) PARA TRANSFORMACIONES
# ============================================================================

def add_gaussian_noise(tensor, std=0.02):
    """Agrega ruido gaussiano leve al tensor (espera torch.Tensor)."""
    return tensor + torch.randn_like(tensor) * std


def clamp_tensor(tensor):
    """Clamp entre 0 y 1."""
    return torch.clamp(tensor, 0, 1)


def identity_transform(tensor):
    """Transformación identidad (útil para validación)."""
    return tensor


# ============================================================================
# AUGMENTACIÓN AVANZADA
# ============================================================================

class AdvancedAugmentation:
    """Augmentación basada en transformaciones espaciales"""
    
    @staticmethod
    def get_train_transforms():
        """Transformaciones para entrenamiento con data augmentation"""
        return transforms.Compose([
            transforms.RandomRotation(20, fill=0),
            transforms.RandomAffine(
                degrees=0,
                translate=(0.15, 0.15),
                scale=(0.85, 1.15),
                fill=0
            ),
            transforms.RandomPerspective(distortion_scale=0.2, p=0.5, fill=0),
            transforms.Lambda(add_gaussian_noise),  # función top-level picklable
            transforms.Lambda(clamp_tensor)
        ])
    
    @staticmethod
    def get_val_transforms():
        """Transformaciones para validación (sin augmentación)"""
        return transforms.Compose([
            transforms.Lambda(identity_transform)
        ])