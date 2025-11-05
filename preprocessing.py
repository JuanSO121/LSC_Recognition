"""
Sistema de Reconocimiento LSC - Preprocesamiento
Procesamiento de Imágenes Digital en el Dominio Espacial
"""

import cv2
import numpy as np
from config import Config


class ImagePreprocessor:
    """
    Implementa técnicas de procesamiento de imagenes digitales en el dominio espacial para mejorar
    la calidad de las imágenes antes del procesamiento por CNN.
    
    Pipeline: Conversión → Resize → Filtrado → Ecualización → Normalización
    """
    
    @staticmethod
    def apply_clahe(image: np.ndarray) -> np.ndarray:
        """
        Aplica CLAHE (Contrast Limited Adaptive Histogram Equalization).
        
        es una técnica de ecualización de histograma adaptativa que
        trabaja en bloques locales de la imagen, esto hace que tome mejor el contraste local
        sin amplificar de mas el ruido. 
        es util para resaltar detalles de la mano en en donde la iluminación no es la adecuada.
        
        Parámetros:
        - clipLimit=2.0: Limita amplificación de contraste para evitar ruido
        - tileGridSize=(8,8): Divide la imagen en bloques de 8x8 píxeles
        """
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(image)
    
    @staticmethod
    def denoise_image(image: np.ndarray) -> np.ndarray:
        """
        Aplica filtro bilateral para reducción de ruido.
        
        El filtro bilateral es una operación de vecindad que suaviza
        la imagen preservando bordes. Combina información espacial
        y de intensidad para el filtrado selectivo.
        
        Parámetros:
        - d=5: Diámetro del vecindario de píxeles
        - sigmaColor=50: Filtro de color en espacio de intensidad
        - sigmaSpace=50: Filtro de coordenadas en espacio espacial
        """
        return cv2.bilateralFilter(image, 5, 50, 50)
    
    @staticmethod
    def normalize_robust(image: np.ndarray) -> np.ndarray:
        """
        Normalización robusta usando percentiles.
        
        Operación puntual que normaliza intensidades al rango [0,1]
        usando percentiles en lugar de min/max para mayor robustez
        ante valores atípicos. Aplica la transformación:
        s = (r - p2) / (p98 - p2)
        """
        p2, p98 = np.percentile(image, (2, 98))
        image = np.clip(image, p2, p98)
        image = (image - p2) / (p98 - p2 + 1e-8)
        return image
    
    @staticmethod
    def preprocess(image: np.ndarray) -> np.ndarray:
        """
        Pipeline completo de preprocesamiento en el dominio espacial.
        
        Secuencia de operaciones:
        1. Conversión a escala de grises (reducción de canales)
        2. Redimensionamiento (interpolación LANCZOS4)
        3. Filtrado bilateral (operación de vecindad - reducción de ruido)
        4. CLAHE (ecualización adaptativa de histograma)
        5. Normalización robusta (transformación de intensidad)
        
        Combina operaciones puntuales y de vecindad para optimizar
        la imagen antes de la extracción de características por CNN.
        """
        # Conversión a escala de grises (operación puntual)
        if len(image.shape) == 3:
            if image.shape[2] == 4:  # RGBA
                gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
            else:  # RGB/BGR
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Redimensionamiento con interpolación de alta calidad
        resized = cv2.resize(gray, (Config.IMG_SIZE, Config.IMG_SIZE), 
                            interpolation=cv2.INTER_LANCZOS4)
        
        # Filtrado bilateral (operación de vecindad para reducir ruido)
        denoised = ImagePreprocessor.denoise_image(resized)
        
        # CLAHE (ecualización adaptativa del histograma)
        equalized = ImagePreprocessor.apply_clahe(denoised)
        
        # Normalización robusta (operación puntual)
        normalized = ImagePreprocessor.normalize_robust(equalized)
        
        return normalized.astype(np.float32)