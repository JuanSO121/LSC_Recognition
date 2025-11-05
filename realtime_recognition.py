"""
Sistema de Reconocimiento LSC - Reconocimiento en Tiempo Real
Interfaz gráfica mejorada con acumulación de letras
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import threading
from collections import deque, Counter
import time
import os

from config import Config
from model import ImprovedLSCNet
from preprocessing import ImagePreprocessor


class HandTracker:
    """Detector y seguidor de manos usando MediaPipe o contornos"""
    
    def __init__(self):
        self.use_mediapipe = False
        self.mp_hands = None
        self.hands = None
        
        # Intentar cargar MediaPipe
        try:
            import mediapipe as mp
            self.mp_hands = mp.solutions.hands
            self.hands = self.mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=1,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            self.use_mediapipe = True
            print(" MediaPipe activado para detección de manos")
        except ImportError:
            print("MediaPipe no disponible, usando detección por contornos")
        
        # Parámetros para detección por contornos (fallback)
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=16, detectShadows=True
        )
        
        # Suavizado de bbox
        self.bbox_buffer = deque(maxlen=5)
        self.last_valid_bbox = None
    
    def detect_hand_mediapipe(self, frame):
        """Detecta mano usando MediaPipe"""
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(frame_rgb)
        
        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            
            # Obtener bbox de los landmarks
            h, w, _ = frame.shape
            x_coords = [lm.x * w for lm in hand_landmarks.landmark]
            y_coords = [lm.y * h for lm in hand_landmarks.landmark]
            
            x1 = int(min(x_coords))
            y1 = int(min(y_coords))
            x2 = int(max(x_coords))
            y2 = int(max(y_coords))
            
            # Expandir bbox para capturar toda la mano
            margin = 40
            x1 = max(0, x1 - margin)
            y1 = max(0, y1 - margin)
            x2 = min(w, x2 + margin)
            y2 = min(h, y2 + margin)
            
            # Hacer el bbox cuadrado
            width = x2 - x1
            height = y2 - y1
            size = max(width, height)
            
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            
            x1 = max(0, center_x - size // 2)
            y1 = max(0, center_y - size // 2)
            x2 = min(w, x1 + size)
            y2 = min(h, y1 + size)
            
            return (x1, y1, x2, y2), hand_landmarks
        
        return None, None
    
    def detect_hand_contours(self, frame):
        """Detecta mano usando detección de contornos (fallback)"""
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        
        # Rango de color de piel en YCrCb
        lower_skin = np.array([0, 133, 77], dtype=np.uint8)
        upper_skin = np.array([255, 173, 127], dtype=np.uint8)
        
        # Máscara de piel
        mask = cv2.inRange(ycrcb, lower_skin, upper_skin)
        
        # Limpieza morfológica
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        
        # Blur para reducir ruido
        mask = cv2.GaussianBlur(mask, (5, 5), 0)
        
        # Encontrar contornos
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # Obtener el contorno más grande
            largest_contour = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest_contour)
            
            # Filtrar contornos muy pequeños
            if area > 5000:
                x, y, w, h = cv2.boundingRect(largest_contour)
                
                # Expandir bbox
                margin = 30
                x1 = max(0, x - margin)
                y1 = max(0, y - margin)
                x2 = min(frame.shape[1], x + w + margin)
                y2 = min(frame.shape[0], y + h + margin)
                
                # Hacer cuadrado
                width = x2 - x1
                height = y2 - y1
                size = max(width, height)
                
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2
                
                x1 = max(0, center_x - size // 2)
                y1 = max(0, center_y - size // 2)
                x2 = min(frame.shape[1], x1 + size)
                y2 = min(frame.shape[0], y1 + size)
                
                return (x1, y1, x2, y2), mask
        
        return None, mask
    
    def smooth_bbox(self, bbox):
        """Suaviza el bbox con promedio móvil"""
        if bbox is None:
            return self.last_valid_bbox
        
        self.bbox_buffer.append(bbox)
        
        if len(self.bbox_buffer) >= 3:
            # Promedio de las últimas detecciones
            avg_bbox = [
                int(np.mean([b[i] for b in self.bbox_buffer]))
                for i in range(4)
            ]
            self.last_valid_bbox = tuple(avg_bbox)
            return tuple(avg_bbox)
        
        self.last_valid_bbox = bbox
        return bbox
    
    def detect_hand(self, frame):
        """Detecta y rastrea la mano en el frame"""
        bbox = None
        extra_data = None
        
        if self.use_mediapipe:
            bbox, extra_data = self.detect_hand_mediapipe(frame)
        
        if bbox is None:
            bbox, extra_data = self.detect_hand_contours(frame)
        
        # Suavizar bbox
        bbox = self.smooth_bbox(bbox)
        
        return bbox, extra_data


class RealtimeRecognizer:
    """Reconocedor en tiempo real con seguimiento automático de mano"""
    
    def __init__(self, model_path=Config.MODEL_PATH):
        self.device = Config.DEVICE
        
        self.model = ImprovedLSCNet().to(self.device)
        self.hand_tracker = HandTracker()
        
        if os.path.exists(model_path):
            print(f" Cargando modelo desde {model_path}")
            checkpoint = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print(f" Modelo cargado (val_acc: {checkpoint.get('val_acc', 0):.2f}%)")
        else:
            print("Modelo no encontrado.")
        
        self.model.eval()
        self.cap = None
        self.is_running = False
        self.prediction_buffer = deque(maxlen=Config.PREDICTION_BUFFER_SIZE)
        self.fps = 0
        self.last_time = time.time()
        self.hand_detected = False
        
        self.last_confirmed_letter = None
        self.letter_stable_count = 0
        self.stability_threshold = 8  # Frames necesarios para confirmar una letra
    
    def start_camera(self, camera_index=0):
        """Inicia la captura de video"""
        self.cap = cv2.VideoCapture(camera_index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.is_running = True
    
    def stop_camera(self):
        """Detiene la captura de video"""
        self.is_running = False
        if self.cap:
            self.cap.release()
    
    def predict_frame(self, frame, bbox=None):
        """
        Predice la letra LSC en un frame
        bbox: (x1, y1, x2, y2) región de la mano
        """
        if bbox is None:
            self.hand_detected = False
            return "?", 0.0, np.zeros(len(Config.ALPHABET))
        
        self.hand_detected = True
        
        # Extraer ROI
        x1, y1, x2, y2 = bbox
        roi = frame[y1:y2, x1:x2]
        
        if roi.size == 0 or roi.shape[0] < 20 or roi.shape[1] < 20:
            return "?", 0.0, np.zeros(len(Config.ALPHABET))
        
        # Preprocesar
        try:
            processed = ImagePreprocessor.preprocess(roi)
        except Exception as e:
            return "?", 0.0, np.zeros(len(Config.ALPHABET))
        
        # Convertir a tensor
        tensor = torch.FloatTensor(processed).unsqueeze(0).unsqueeze(0)
        tensor = tensor.to(self.device)
        
        # Predecir
        with torch.no_grad():
            outputs = self.model(tensor)
            probabilities = F.softmax(outputs, dim=1)[0]
            probabilities = probabilities.cpu().numpy()
        
        # Obtener mejor clase
        class_idx = np.argmax(probabilities)
        confidence = probabilities[class_idx]
        letter = Config.ALPHABET[class_idx]
        
        # Suavizado temporal
        self.prediction_buffer.append((letter, confidence))
        
        if len(self.prediction_buffer) >= 3:
            letters = [p[0] for p in self.prediction_buffer]
            letter_counts = Counter(letters)
            letter = letter_counts.most_common(1)[0][0]
            
            confidences = [p[1] for p in self.prediction_buffer if p[0] == letter]
            confidence = np.mean(confidences)
        
        return letter, confidence, probabilities
    
    def calculate_fps(self):
        """Calcula FPS con suavizado exponencial"""
        current_time = time.time()
        fps = 1 / (current_time - self.last_time + 1e-6)
        self.last_time = current_time
        self.fps = 0.9 * self.fps + 0.1 * fps
        return self.fps


class LSCRecognizerGUI:
    """Interfaz gráfica mejorada para reconocimiento en tiempo real"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("Sistema de Reconocimiento LSC - USB Cali")
        self.root.geometry("1400x800")
        self.root.configure(bg='#faf8f3')
        
        self.recognizer = RealtimeRecognizer()
        self.is_camera_on = False
        
        self.spelled_text = ""
        
        self.create_widgets()
        self.processing_thread = None
    
    def create_widgets(self):
        """Crea la interfaz gráfica mejorada con estilo vintage"""
        main_frame = tk.Frame(self.root, bg='#faf8f3')
        main_frame.pack(fill='both', expand=True, padx=30, pady=20)
        
        # HEADER
        header_frame = tk.Frame(main_frame, bg='#faf8f3')
        header_frame.pack(fill='x', pady=(0, 20))
        
        title = tk.Label(
            header_frame,
            text="Reconocimiento LSC",
            font=('Georgia', 32, 'bold'),
            bg='#faf8f3',
            fg='#8b6f47'
        )
        title.pack()
        
        subtitle = tk.Label(
            header_frame,
            text="Universidad de San Buenaventura Cali • Procesamiento Digital de Imágenes",
            font=('Georgia', 11),
            bg='#faf8f3',
            fg='#6b5d4f'
        )
        subtitle.pack(pady=(5, 0))
        
        separator = tk.Frame(header_frame, height=2, bg='#d4c4a8')
        separator.pack(fill='x', pady=(15, 0))
        
        # CONTENIDO PRINCIPAL
        content_frame = tk.Frame(main_frame, bg='#faf8f3')
        content_frame.pack(fill='both', expand=True)
        
        left_frame = tk.Frame(content_frame, bg='#faf8f3')
        left_frame.pack(side='left', fill='both', expand=True, padx=(0, 15))
        
        controls_frame = tk.Frame(left_frame, bg='#f5f1e8', relief='solid', bd=1, highlightbackground='#d4c4a8', highlightthickness=1)
        controls_frame.pack(fill='x', pady=(0, 15))
        
        controls_inner = tk.Frame(controls_frame, bg='#f5f1e8')
        controls_inner.pack(padx=20, pady=15)
        
        self.btn_camera = tk.Button(
            controls_inner,
            text="▶  Iniciar Cámara",
            command=self.toggle_camera,
            bg='#6b7c59',
            fg='#faf8f3',
            font=('Georgia', 12, 'bold'),
            padx=30,
            pady=12,
            relief='raised',
            cursor='hand2',
            activebackground='#5a6b4a',
            activeforeground='#faf8f3',
            bd=2
        )
        self.btn_camera.pack(side='left', padx=5)
        
        status_container = tk.Frame(controls_inner, bg='#f5f1e8')
        status_container.pack(side='left', padx=20)
        
        self.label_status = tk.Label(
            status_container,
            text="● Inactivo",
            font=('Georgia', 11),
            bg='#f5f1e8',
            fg='#6b5d4f'
        )
        self.label_status.pack(anchor='w')
        
        self.label_hand_status = tk.Label(
            status_container,
            text="Mano: No detectada",
            font=('Georgia', 11),
            bg='#f5f1e8',
            fg='#6b5d4f'
        )
        self.label_hand_status.pack(anchor='w', pady=(3, 0))
        
        video_container = tk.Frame(left_frame, bg='#e8dcc4', relief='solid', bd=2, highlightbackground='#d4c4a8', highlightthickness=2)
        video_container.pack(fill='both', expand=True)
        
        # Canvas para el video
        self.canvas = tk.Canvas(
            video_container,
            width=640,
            height=480,
            bg='#3d2f1f',
            highlightthickness=0
        )
        self.canvas.pack(padx=5, pady=5)
        
        video_info = tk.Frame(video_container, bg='#e8dcc4')
        video_info.pack(fill='x', padx=15, pady=(5, 10))
        
        self.label_fps = tk.Label(
            video_info,
            text="FPS: 0.0",
            font=('Georgia', 10),
            bg='#e8dcc4',
            fg='#6b5d4f'
        )
        self.label_fps.pack(side='left')
        
        self.label_device = tk.Label(
            video_info,
            text=f"Dispositivo: {Config.DEVICE}",
            font=('Georgia', 10),
            bg='#e8dcc4',
            fg='#6b5d4f'
        )
        self.label_device.pack(side='right')
        
        # PANEL DERECHO (Resultados)
        right_frame = tk.Frame(content_frame, bg='#f5f1e8', width=400, relief='solid', bd=2, highlightbackground='#d4c4a8', highlightthickness=2)
        right_frame.pack(side='right', fill='both', padx=(15, 0))
        right_frame.pack_propagate(False)
        
        prediction_frame = tk.Frame(right_frame, bg='#f5f1e8')
        prediction_frame.pack(fill='x', padx=20, pady=20)
        
        pred_title = tk.Label(
            prediction_frame,
            text="Letra Detectada",
            font=('Georgia', 16, 'bold'),
            bg='#f5f1e8',
            fg='#8b6f47'
        )
        pred_title.pack(pady=(0, 10))
        
        self.label_prediction = tk.Label(
            prediction_frame,
            text="---",
            font=('Georgia', 72, 'bold'),
            bg='#f5f1e8',
            fg='#3d2f1f'
        )
        self.label_prediction.pack(pady=15)
        
        self.label_confidence = tk.Label(
            prediction_frame,
            text="Confianza: ---%",
            font=('Georgia', 13),
            bg='#f5f1e8',
            fg='#6b5d4f'
        )
        self.label_confidence.pack()
        
        sep2 = tk.Frame(right_frame, height=2, bg='#d4c4a8')
        sep2.pack(fill='x', padx=20, pady=20)
        
        spelled_frame = tk.Frame(right_frame, bg='#f5f1e8')
        spelled_frame.pack(fill='both', expand=True, padx=20, pady=(0, 20))
        
        spelled_title = tk.Label(
            spelled_frame,
            text="Texto Deletreado",
            font=('Georgia', 16, 'bold'),
            bg='#f5f1e8',
            fg='#8b6f47'
        )
        spelled_title.pack(pady=(0, 10))
        
        text_container = tk.Frame(spelled_frame, bg='#e8dcc4', relief='solid', bd=2, highlightbackground='#d4c4a8', highlightthickness=1)
        text_container.pack(fill='both', expand=True, pady=(0, 15))
        
        self.text_spelled = tk.Text(
            text_container,
            font=('Courier New', 16, 'bold'),
            bg='#faf8f3',
            fg='#3d2f1f',
            wrap='word',
            relief='flat',
            padx=15,
            pady=15,
            height=6,
            insertbackground='#8b6f47'
        )
        self.text_spelled.pack(fill='both', expand=True, padx=3, pady=3)
        
        text_controls = tk.Frame(spelled_frame, bg='#f5f1e8')
        text_controls.pack(fill='x')
        
        btn_space = tk.Button(
            text_controls,
            text="Espacio",
            command=self.add_space,
            bg='#8b6f47',
            fg='#faf8f3',
            font=('Georgia', 11, 'bold'),
            padx=20,
            pady=8,
            relief='raised',
            cursor='hand2',
            activebackground='#7a5f3a',
            activeforeground='#faf8f3',
            bd=2
        )
        btn_space.pack(side='left', padx=(0, 5))
        
        btn_backspace = tk.Button(
            text_controls,
            text="← Borrar",
            command=self.backspace,
            bg='#8b6f47',
            fg='#faf8f3',
            font=('Georgia', 11, 'bold'),
            padx=20,
            pady=8,
            relief='raised',
            cursor='hand2',
            activebackground='#7a5f3a',
            activeforeground='#faf8f3',
            bd=2
        )
        btn_backspace.pack(side='left', padx=5)
        
        btn_clear = tk.Button(
            text_controls,
            text="✕ Limpiar",
            command=self.clear_text,
            bg='#c17767',
            fg='#faf8f3',
            font=('Georgia', 11, 'bold'),
            padx=20,
            pady=8,
            relief='raised',
            cursor='hand2',
            activebackground='#a86657',
            activeforeground='#faf8f3',
            bd=2
        )
        btn_clear.pack(side='right')
    
    def add_letter(self, letter):
        """Añade una letra al texto deletreado"""
        self.spelled_text += letter
        self.text_spelled.delete('1.0', 'end')
        self.text_spelled.insert('1.0', self.spelled_text)
    
    def add_space(self):
        """Añade un espacio al texto"""
        self.spelled_text += " "
        self.text_spelled.delete('1.0', 'end')
        self.text_spelled.insert('1.0', self.spelled_text)
    
    def backspace(self):
        """Elimina el último carácter"""
        if self.spelled_text:
            self.spelled_text = self.spelled_text[:-1]
            self.text_spelled.delete('1.0', 'end')
            self.text_spelled.insert('1.0', self.spelled_text)
    
    def clear_text(self):
        """Limpia todo el texto"""
        self.spelled_text = ""
        self.text_spelled.delete('1.0', 'end')
    
    def toggle_camera(self):
        """Inicia o detiene la cámara"""
        if not self.is_camera_on:
            self.recognizer.start_camera()
            self.is_camera_on = True
            self.btn_camera.config(text="⏸  Detener Cámara", bg='#c17767', activebackground='#a86657')
            self.label_status.config(text="● Ejecutando", fg='#6b7c59')
            
            self.processing_thread = threading.Thread(target=self.process_video, daemon=True)
            self.processing_thread.start()
        else:
            self.recognizer.stop_camera()
            self.is_camera_on = False
            self.btn_camera.config(text="▶  Iniciar Cámara", bg='#6b7c59', activebackground='#5a6b4a')
            self.label_status.config(text="● Inactivo", fg='#6b5d4f')
            self.label_prediction.config(text="---")
            self.label_confidence.config(text="Confianza: ---%")
            self.label_hand_status.config(text="Mano: No detectada", fg='#6b5d4f')
    
    def process_video(self):
        """Procesa el video en tiempo real con acumulación de letras"""
        while self.is_camera_on and self.recognizer.cap and self.recognizer.cap.isOpened():
            ret, frame = self.recognizer.cap.read()
            if not ret:
                break
            
            # Detectar mano
            bbox, extra_data = self.recognizer.hand_tracker.detect_hand(frame)
            
            # Predecir solo si hay mano detectada
            if bbox:
                letter, conf, probs = self.recognizer.predict_frame(frame, bbox)
            else:
                letter, conf = "?", 0.0
            
            if conf >= Config.CONFIDENCE_THRESHOLD and letter != "?":
                if letter == self.recognizer.last_confirmed_letter:
                    self.recognizer.letter_stable_count += 1
                else:
                    self.recognizer.last_confirmed_letter = letter
                    self.recognizer.letter_stable_count = 1
                
                # Si la letra ha sido estable por suficientes frames, añadirla
                if self.recognizer.letter_stable_count == self.recognizer.stability_threshold:
                    self.add_letter(letter)
                    self.root.after(0, lambda: self.label_prediction.config(fg='#6b7c59'))
                    self.root.after(200, lambda: self.label_prediction.config(fg='#3d2f1f'))
            else:
                self.recognizer.letter_stable_count = 0
            
            fps = self.recognizer.calculate_fps()
            
            # Dibujar en el frame
            display = frame.copy()
            h, w = display.shape[:2]
            
            # Dibujar bbox de seguimiento
            if bbox:
                x1, y1, x2, y2 = bbox
                
                if conf >= Config.CONFIDENCE_THRESHOLD:
                    color = (89, 124, 107)  # Verde oliva en BGR
                    thickness = 3
                else:
                    color = (103, 111, 139)  # Marrón cálido en BGR
                    thickness = 2
                
                # Dibujar rectángulo principal
                cv2.rectangle(display, (x1, y1), (x2, y2), color, thickness)
                
                # Dibujar esquinas decorativas
                corner_length = 25
                cv2.line(display, (x1, y1), (x1 + corner_length, y1), color, thickness + 1)
                cv2.line(display, (x1, y1), (x1, y1 + corner_length), color, thickness + 1)
                cv2.line(display, (x2, y1), (x2 - corner_length, y1), color, thickness + 1)
                cv2.line(display, (x2, y1), (x2, y1 + corner_length), color, thickness + 1)
                cv2.line(display, (x1, y2), (x1 + corner_length, y2), color, thickness + 1)
                cv2.line(display, (x1, y2), (x1, y2 - corner_length), color, thickness + 1)
                cv2.line(display, (x2, y2), (x2 - corner_length, y2), color, thickness + 1)
                cv2.line(display, (x2, y2), (x2, y2 - corner_length), color, thickness + 1)
                
                # Etiqueta sobre el bbox
                label_text = f"{letter} ({conf*100:.0f}%)"
                (label_w, label_h), _ = cv2.getTextSize(
                    label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2
                )
                
                cv2.rectangle(display, (x1, y1 - label_h - 15), 
                            (x1 + label_w + 15, y1), color, -1)
                cv2.putText(display, label_text, (x1 + 7, y1 - 7),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (250, 248, 243), 2)
                
                if conf >= Config.CONFIDENCE_THRESHOLD:
                    progress = self.recognizer.letter_stable_count / self.recognizer.stability_threshold
                    bar_width = int((x2 - x1) * progress)
                    cv2.rectangle(display, (x1, y2 + 5), (x1 + bar_width, y2 + 15), color, -1)
                    cv2.rectangle(display, (x1, y2 + 5), (x2, y2 + 15), color, 2)
            
            panel_height = 100
            overlay = display.copy()
            cv2.rectangle(overlay, (0, 0), (w, panel_height), (228, 220, 196), -1)  # Beige en BGR
            cv2.addWeighted(overlay, 0.85, display, 0.15, 0, display)
            
            # Estado de detección
            if bbox:
                status_text = "MANO DETECTADA"
                status_color = (89, 124, 107)  # Verde oliva
            else:
                status_text = "BUSCANDO MANO..."
                status_color = (103, 111, 139)  # Marrón
            
            cv2.putText(display, status_text, (20, 35),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
            
            # Predicción actual
            if conf >= Config.CONFIDENCE_THRESHOLD:
                pred_color = (89, 124, 107)  # Verde oliva
                status_icon = ""
            else:
                pred_color = (79, 93, 107)  # Gris vintage
                status_icon = "?"
            
            cv2.putText(display, f"Letra: {status_icon} {letter}", (20, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, pred_color, 2)
            
            # FPS en esquina superior derecha
            cv2.putText(display, f"FPS: {fps:.1f}", (w - 130, 35),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (61, 47, 31), 2)  # Marrón oscuro
            
            # Instrucciones en la parte inferior
            if not bbox:
                instruction = "Coloque su mano frente a la camara"
                (inst_w, inst_h), _ = cv2.getTextSize(
                    instruction, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
                )
                cv2.rectangle(display, ((w - inst_w) // 2 - 10, h - 50),
                            ((w + inst_w) // 2 + 10, h - 15), (228, 220, 196), -1)
                cv2.putText(display, instruction, 
                           ((w - inst_w) // 2, h - 25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (61, 47, 31), 2)
            
            # Convertir para mostrar en canvas
            display_rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(display_rgb)
            imgtk = ImageTk.PhotoImage(image=img_pil)
            
            # Actualizar canvas
            try:
                self.canvas.create_image(0, 0, anchor='nw', image=imgtk)
                self.canvas.imgtk = imgtk
            except Exception:
                pass
            
            self.label_prediction.config(text=letter)
            
            if conf >= Config.CONFIDENCE_THRESHOLD:
                self.label_confidence.config(
                    text=f"Confianza: {conf*100:.1f}%",
                    fg='#6b7c59'
                )
            else:
                self.label_confidence.config(
                    text=f"Confianza: {conf*100:.1f}%",
                    fg='#6b5d4f'
                )
            
            self.label_fps.config(text=f"FPS: {fps:.1f}")
            
            # Estado de detección de mano
            if bbox:
                self.label_hand_status.config(
                    text="Mano:  Detectada",
                    fg='#6b7c59'
                )
            else:
                self.label_hand_status.config(
                    text="Mano: ✗ No detectada",
                    fg='#c17767'
                )
            
            time.sleep(0.01)
    
    def on_closing(self):
        """Maneja el cierre de la aplicación"""
        if self.is_camera_on:
            self.recognizer.stop_camera()
        self.root.destroy()


def run_realtime_recognition():
    """Función principal para reconocimiento en tiempo real"""
    if not os.path.exists(Config.MODEL_PATH):
        print("\nModelo no encontrado. Debe entrenar el modelo primero.")
        print(f"Ejecute: python train.py")
        return
    
    print("\nIniciando reconocimiento en tiempo real con interfaz mejorada\n")
    
    root = tk.Tk()
    app = LSCRecognizerGUI(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()


if __name__ == "__main__":
    run_realtime_recognition()
