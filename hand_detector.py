"""
Sistema de Reconocimiento LSC - Detección de Manos
Detector automático usando segmentación por color en espacio YCrCb
"""

import cv2
import numpy as np


class HandDetector:
    """
    Detector de manos usando segmentación por color en espacio YCrCb
    Basado en técnicas de procesamiento digital de imágenes
    """
    
    def __init__(self):
        # Rangos de color de piel en espacio YCrCb (más robusto que RGB)
        self.lower_skin = np.array([0, 133, 77], dtype=np.uint8)
        self.upper_skin = np.array([255, 173, 127], dtype=np.uint8)
        
        # Parámetros de detección
        self.min_area = 5000  # Área mínima para considerar una mano
        self.max_area = 100000  # Área máxima
        
        # Suavizado temporal
        self.bbox_history = []
        self.max_history = 5
    
    def detect_skin(self, frame):
        """
        Detecta regiones de piel usando segmentación en espacio YCrCb
        
        Técnicas aplicadas:
        - Conversión de espacio de color (RGB -> YCrCb)
        - Umbralización (binarización)
        - Operaciones morfológicas (apertura, cierre)
        """
        # Convertir a YCrCb (mejor para detección de piel)
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        
        # Umbralización para detectar piel
        skin_mask = cv2.inRange(ycrcb, self.lower_skin, self.upper_skin)
        
        # Operaciones morfológicas para limpiar ruido
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        
        # Apertura: erosión seguida de dilatación (elimina ruido pequeño)
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel, iterations=2)
        
        # Cierre: dilatación seguida de erosión (rellena huecos)
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        
        # Dilatación adicional para unir regiones cercanas
        skin_mask = cv2.dilate(skin_mask, kernel, iterations=1)
        
        return skin_mask
    
    def find_largest_contour(self, mask):
        """
        Encuentra el contorno más grande (probablemente la mano)
        
        Técnicas aplicadas:
        - Detección de bordes
        - Análisis de contornos
        - Filtrado por área
        """
        # Encontrar contornos
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return None
        
        # Filtrar por área
        valid_contours = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if self.min_area < area < self.max_area:
                valid_contours.append(cnt)
        
        if not valid_contours:
            return None
        
        # Retornar el contorno más grande
        largest_contour = max(valid_contours, key=cv2.contourArea)
        return largest_contour
    
    def get_bounding_box(self, contour, frame_shape):
        """
        Obtiene bounding box cuadrado centrado en el contorno
        """
        if contour is None:
            return None
        
        # Obtener bounding box del contorno
        x, y, w, h = cv2.boundingRect(contour)
        
        # Calcular centro
        cx = x + w // 2
        cy = y + h // 2
        
        # Hacer el bounding box cuadrado y más grande
        size = int(max(w, h) * 1.3)  # 30% más grande
        size = min(size, 400)  # Limitar tamaño máximo
        
        # Calcular coordenadas del cuadrado centrado
        x1 = max(0, cx - size // 2)
        y1 = max(0, cy - size // 2)
        x2 = min(frame_shape[1], x1 + size)
        y2 = min(frame_shape[0], y1 + size)
        
        # Ajustar si se sale del frame
        if x2 - x1 < size:
            x1 = max(0, x2 - size)
        if y2 - y1 < size:
            y1 = max(0, y2 - size)
        
        return (x1, y1, x2, y2)
    
    def smooth_bbox(self, bbox):
        """
        Suaviza el bounding box usando promedio temporal
        """
        if bbox is None:
            return None
        
        # Agregar a historial
        self.bbox_history.append(bbox)
        if len(self.bbox_history) > self.max_history:
            self.bbox_history.pop(0)
        
        # Promediar últimas detecciones
        if len(self.bbox_history) < 3:
            return bbox
        
        avg_bbox = np.mean(self.bbox_history, axis=0).astype(int)
        return tuple(avg_bbox)
    
    def detect_hand(self, frame):
        """
        Detecta la mano en el frame y retorna el bounding box
        
        Retorna:
            tuple: (x1, y1, x2, y2) coordenadas del bounding box o None
            np.ndarray: Máscara de segmentación para visualización
        """
        # Detectar piel
        skin_mask = self.detect_skin(frame)
        
        # Encontrar contorno más grande
        largest_contour = self.find_largest_contour(skin_mask)
        
        # Obtener bounding box
        bbox = self.get_bounding_box(largest_contour, frame.shape)
        
        # Suavizar con historial
        if bbox is not None:
            bbox = self.smooth_bbox(bbox)
        else:
            self.bbox_history.clear()
        
        return bbox, skin_mask
    
    def draw_detection(self, frame, bbox, label="", confidence=0.0):
        """
        Dibuja el resultado de la detección en el frame
        """
        display = frame.copy()
        
        if bbox is not None:
            x1, y1, x2, y2 = bbox
            
            # Color según confianza
            if confidence >= 0.65:
                color = (0, 255, 136)  # Verde
                status = "✓ Detectado"
            else:
                color = (136, 136, 136)  # Gris
                status = "? Detectando..."
            
            # Dibujar bounding box
            cv2.rectangle(display, (x1, y1), (x2, y2), color, 3)
            
            # Dibujar esquinas (efecto moderno)
            corner_length = 30
            thickness = 4
            
            # Esquina superior izquierda
            cv2.line(display, (x1, y1), (x1 + corner_length, y1), color, thickness)
            cv2.line(display, (x1, y1), (x1, y1 + corner_length), color, thickness)
            
            # Esquina superior derecha
            cv2.line(display, (x2, y1), (x2 - corner_length, y1), color, thickness)
            cv2.line(display, (x2, y1), (x2, y1 + corner_length), color, thickness)
            
            # Esquina inferior izquierda
            cv2.line(display, (x1, y2), (x1 + corner_length, y2), color, thickness)
            cv2.line(display, (x1, y2), (x1, y2 - corner_length), color, thickness)
            
            # Esquina inferior derecha
            cv2.line(display, (x2, y2), (x2 - corner_length, y2), color, thickness)
            cv2.line(display, (x2, y2), (x2, y2 - corner_length), color, thickness)
            
            # Texto de estado
            text_size = cv2.getTextSize(status, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
            text_x = x1
            text_y = y1 - 10
            
            if text_y < 30:
                text_y = y2 + 30
            
            # Fondo para el texto
            cv2.rectangle(display, 
                         (text_x, text_y - text_size[1] - 10),
                         (text_x + text_size[0] + 10, text_y + 5),
                         (0, 0, 0), -1)
            cv2.rectangle(display, 
                         (text_x, text_y - text_size[1] - 10),
                         (text_x + text_size[0] + 10, text_y + 5),
                         color, 2)
            
            cv2.putText(display, status, (text_x + 5, text_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Mostrar predicción si existe
            if label and confidence >= 0.65:
                pred_text = f"{label} ({confidence*100:.0f}%)"
                pred_size = cv2.getTextSize(pred_text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)[0]
                
                # Centrar el texto en el bounding box
                pred_x = x1 + (x2 - x1 - pred_size[0]) // 2
                pred_y = y1 + (y2 - y1) // 2
                
                # Fondo para predicción
                cv2.rectangle(display,
                             (pred_x - 10, pred_y - pred_size[1] - 10),
                             (pred_x + pred_size[0] + 10, pred_y + 10),
                             (0, 0, 0), -1)
                
                cv2.putText(display, pred_text, (pred_x, pred_y),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
        
        return display