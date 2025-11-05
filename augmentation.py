"""
Sistema de Reconocimiento LSC - Data Augmentation
Transformaciones picklables para DataLoader
"""

import torch
from torchvision import transforms


# ============================================================================
# FUNCIONES (PICKLABLES) PARA TRANSFORMACIONES
# ============================================================================

def add_gaussian_noise(tensor, std=0.02):
    """
    Añade ruido gaussiano al tensor para data augmentation.
    
    El ruido gaussiano simula variaciones aleatorias en la intensidad de los píxeles,
    similar al ruido que se encuentra en sensores de cámaras reales.
    Esto mejora la robustez del modelo ante condiciones no ideales.
    
    Args:
        tensor: Imagen de entrada en formato tensor
        std: Desviación estándar del ruido (usualmente entre 0.01-0.05)
    """
    return tensor + torch.randn_like(tensor) * std


def clamp_tensor(tensor):
    """
    Limita los valores del tensor al rango [0, 1].
    
    Operación puntual necesaria después de transformaciones que pueden
    generar valores fuera del rango válido de intensidad normalizada.
    """
    return torch.clamp(tensor, 0, 1)


def identity_transform(tensor):
    """
    Transformación identidad para validación (no modifica la imagen).
    """
    return tensor


# ============================================================================
# AUGMENTACIÓN AVANZADA
# ============================================================================

class AdvancedAugmentation:
    """
    Pipeline de data augmentation usando transformaciones geométricas
    y de intensidad para aumentar la variabilidad del dataset.
    """
    
    @staticmethod
    def get_train_transforms():
        """
        Transformaciones para entrenamiento con data augmentation.
        
        Se aplican transformaciones geométricas (rotación, traslación, 
        escalado, perspectiva) seguidas de inyección de ruido para
        simular variaciones realistas en las condiciones de captura.
        """
        return transforms.Compose([
            # Rotación aleatoria hasta ±20° para simular orientación variable
            transforms.RandomRotation(20, fill=0),
            
            # Transformación afín: traslación y escalado aleatorios
            # Simula diferentes posiciones y distancias a la cámara
            transforms.RandomAffine(
                degrees=0,
                translate=(0.15, 0.15),  # Desplazamiento hasta 15%
                scale=(0.85, 1.15),       # Escalado 85%-115%
                fill=0
            ),
            
            # Transformación perspectiva: simula ángulos de vista variables
            transforms.RandomPerspective(distortion_scale=0.2, p=0.5, fill=0),
            
            # Inyección de ruido gaussiano para robustez
            transforms.Lambda(add_gaussian_noise),
            
            # Normalización de rango tras transformaciones
            transforms.Lambda(clamp_tensor)
        ])
    
    @staticmethod
    def get_val_transforms():
        """
        Transformaciones para validación (sin augmentation).
        
        Durante validación no se aplican transformaciones para
        evaluar el rendimiento real del modelo en datos originales.
        """
        return transforms.Compose([
            transforms.Lambda(identity_transform)
        ])