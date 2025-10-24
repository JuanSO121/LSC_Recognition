"""
Sistema de Reconocimiento LSC - Dataset
Gestión de datos con balanceo de clases
"""

import cv2
import torch
from torch.utils.data import Dataset
from pathlib import Path
import numpy as np
from collections import Counter

from config import Config
from preprocessing import ImagePreprocessor


class LSCDataset(Dataset):
    """Dataset personalizado para imágenes LSC"""
    
    def __init__(self, image_paths, transform=None, return_path=False):
        self.image_paths = image_paths
        self.transform = transform
        self.return_path = return_path
        self.letter_to_idx = {letter: idx for idx, letter in enumerate(Config.ALPHABET)}
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path, letter = self.image_paths[idx]
        
        try:
            # Cargar imagen (soporta múltiples formatos)
            image = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
            
            if image is None:
                raise ValueError(f"No se pudo cargar: {img_path}")
            
            # Preprocesamiento completo
            processed = ImagePreprocessor.preprocess(image)
            
            # Convertir a tensor (C, H, W)
            tensor = torch.FloatTensor(processed).unsqueeze(0)
            
            # Aplicar augmentación (transform espera torch.Tensor)
            if self.transform:
                tensor = self.transform(tensor)
            
            label = self.letter_to_idx[letter]
            
            if self.return_path:
                return tensor, label, str(img_path)
            return tensor, label
            
        except Exception as e:
            print(f"Error cargando {img_path}: {e}")
            # Retornar imagen negra en caso de error
            tensor = torch.zeros((1, Config.IMG_SIZE, Config.IMG_SIZE), dtype=torch.float32)
            return tensor, self.letter_to_idx.get(letter, 0)


def prepare_dataset_balanced():
    """
    Prepara y divide el dataset con balanceo de clases.
    Retorna: train_data, val_data, test_data, class_weights
    """
    print("\n📦 Preparando dataset con balanceo de clases...\n")
    
    all_images = []
    class_counts = Counter()
    dataset_dir = Path(Config.DATASET_PATH)
    
    # Recolectar todas las imágenes
    for letter in Config.ALPHABET:
        letter_dir = dataset_dir / letter
        if not letter_dir.exists():
            print(f"⚠️  Carpeta no encontrada: {letter}")
            continue
        
        images = list(letter_dir.glob("*.jpg")) + \
                list(letter_dir.glob("*.png")) + \
                list(letter_dir.glob("*.jpeg")) + \
                list(letter_dir.glob("*.JPG")) + \
                list(letter_dir.glob("*.PNG"))
        
        all_images.extend([(img, letter) for img in images])
        class_counts[letter] = len(images)
    
    # Mostrar distribución
    print("Distribución de clases:")
    for letter, count in sorted(class_counts.items()):
        print(f"  {letter}: {count} imágenes")
    
    # Mezclar
    np.random.shuffle(all_images)
    
    # Dividir
    total = len(all_images)
    test_size = int(total * Config.TEST_SPLIT)
    val_size = int(total * Config.VALIDATION_SPLIT)
    
    train_data = all_images[:total-test_size-val_size]
    val_data = all_images[total-test_size-val_size:total-test_size]
    test_data = all_images[total-test_size:]
    
    print(f"\n📊 Split: Train={len(train_data)}, Val={len(val_data)}, Test={len(test_data)}")
    
    # Calcular pesos de clase para balanceo
    letter_to_idx = {letter: idx for idx, letter in enumerate(Config.ALPHABET)}
    class_sample_count = [0] * len(Config.ALPHABET)
    
    for _, letter in train_data:
        class_sample_count[letter_to_idx[letter]] += 1
    
    # Evitar división por cero en caso de clases vacías
    class_sample_count = [c if c > 0 else 1 for c in class_sample_count]
    
    class_weights = 1. / torch.tensor(class_sample_count, dtype=torch.float)
    class_weights = class_weights / class_weights.sum() * len(Config.ALPHABET)
    
    print(f"\n⚖️  Pesos de clase calculados para balanceo")
    
    return train_data, val_data, test_data, class_weights