"""
Sistema de Reconocimiento LSC - Configuración
Universidad de San Buenaventura Cali
"""

import torch


class Config:
    """Configuración centralizada del sistema"""
    
    # Parámetros de imagen
    IMG_SIZE = 128
    IMG_CHANNELS = 1
    
    # Hiperparámetros de entrenamiento
    BATCH_SIZE = 64
    EPOCHS = 100
    LEARNING_RATE = 0.0005
    WEIGHT_DECAY = 1e-4
    VALIDATION_SPLIT = 0.15
    TEST_SPLIT = 0.10
    
    # Parámetros de reconocimiento en tiempo real
    CONFIDENCE_THRESHOLD = 0.65
    PREDICTION_BUFFER_SIZE = 5
    
    # Rutas
    DATASET_PATH = "dataset_combined"
    MODEL_PATH = "lsc_model_improved.pth"
    
    # Alfabeto LSC
    ALPHABET = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 
                'K', 'L', 'M', 'N', 'NN', 'O', 'P', 'Q', 'R', 'S', 
                'T', 'U', 'V', 'W', 'X', 'Y', 'Z']
    
    # Dispositivo
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')