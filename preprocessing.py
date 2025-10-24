"""
Sistema de Reconocimiento LSC - Preprocesamiento
Técnicas de Procesamiento Digital de Imágenes
"""

import cv2
import numpy as np
from config import Config


class ImagePreprocessor:
    """
    Aplicación de técnicas de Procesamiento Digital de Imágenes:
    - Filtrado espacial (suavizado)
    - Ecualización de histograma (CLAHE)
    - Normalización robusta
    """
    
    @staticmethod
    def apply_clahe(image: np.ndarray) -> np.ndarray:
        """Ecualización Adaptativa del Histograma (CLAHE)"""
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(image)
    
    @staticmethod
    def denoise_image(image: np.ndarray) -> np.ndarray:
        """Filtro bilateral para reducir ruido manteniendo bordes"""
        return cv2.bilateralFilter(image, 5, 50, 50)
    
    @staticmethod
    def normalize_robust(image: np.ndarray) -> np.ndarray:
        """Normalización robusta usando percentiles"""
        p2, p98 = np.percentile(image, (2, 98))
        image = np.clip(image, p2, p98)
        image = (image - p2) / (p98 - p2 + 1e-8)
        return image
    
    @staticmethod
    def preprocess(image: np.ndarray) -> np.ndarray:
        """
        Pipeline completo de preprocesamiento:
        1. Conversión a escala de grises
        2. Redimensionamiento
        3. Filtrado de ruido (dominio espacial)
        4. Ecualización de histograma (CLAHE)
        5. Normalización robusta
        """
        # Convertir a gris si es necesario
        if len(image.shape) == 3:
            if image.shape[2] == 4:  # RGBA
                gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
            else:  # RGB/BGR
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Redimensionar
        resized = cv2.resize(gray, (Config.IMG_SIZE, Config.IMG_SIZE), 
                            interpolation=cv2.INTER_LANCZOS4)
        
        # Aplicar filtro de ruido (operación de vecindad)
        denoised = ImagePreprocessor.denoise_image(resized)
        
        # CLAHE - Ecualización adaptativa del histograma
        equalized = ImagePreprocessor.apply_clahe(denoised)
        
        # Normalización robusta
        normalized = ImagePreprocessor.normalize_robust(equalized)
        
        return normalized.astype(np.float32)