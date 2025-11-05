"""
Sistema de Reconocimiento LSC - Configuración
Universidad de San Buenaventura Cali - Procesamiento Digital de Imágenes
"""

import torch


class Config:
    """
    Configuración centralizada del sistema de reconocimiento LSC.
    Define parámetros para procesamiento de imágenes y entrenamiento.
    """
    
    # Parámetros de imagen
    IMG_SIZE = 128  # Tamaño de imagen procesada (resolución espacial)
    IMG_CHANNELS = 1  # Escala de grises (1 canal de intensidad)
    
    # Hiperparámetros de entrenamiento
    BATCH_SIZE = 64  # Número de imágenes procesadas simultáneamente
    EPOCHS = 100  # Iteraciones completas sobre el dataset
    LEARNING_RATE = 0.0005  # Tasa de aprendizaje para optimización
    WEIGHT_DECAY = 1e-4  # Regularización L2 para prevenir sobreajuste
    VALIDATION_SPLIT = 0.15  # 15% del dataset para validación
    TEST_SPLIT = 0.10  # 10% del dataset para prueba final
    
    # Parámetros de reconocimiento en tiempo real
    CONFIDENCE_THRESHOLD = 0.65  # Umbral de confianza mínimo para predicción válida
    PREDICTION_BUFFER_SIZE = 5  # Tamaño del buffer para suavizado temporal
    
    # Rutas del sistema
    DATASET_PATH = "dataset_combined"  # Directorio con imágenes de entrenamiento
    MODEL_PATH = "lsc_model_improved.pth"  # Archivo del modelo entrenado
    
    # Alfabeto LSC (Lengua de Señas Colombiana)
    # 27 clases: 26 letras + NN (eñe)
    ALPHABET = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 
                'K', 'L', 'M', 'N', 'NN', 'O', 'P', 'Q', 'R', 'S', 
                'T', 'U', 'V', 'W', 'X', 'Y', 'Z']
    
    # Dispositivo de cómputo
    # Usa GPU (CUDA) si está disponible para acelerar procesamiento
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')