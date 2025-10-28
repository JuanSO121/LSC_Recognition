"""
Sistema de Reconocimiento LSC - Reconocimiento en Tiempo Real
Interfaz gráfica con procesamiento de video en vivo y seguimiento automático de mano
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
            print("✓ MediaPipe activado para detección de manos")
        except ImportError:
            print("⚠️  MediaPipe no disponible, usando detección por contornos")
        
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
        # Convertir a YCrCb para mejor detección de piel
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
            print(f"📦 Cargando modelo desde {model_path}")
            checkpoint = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print(f"✓ Modelo cargado (val_acc: {checkpoint.get('val_acc', 0):.2f}%)")
        else:
            print("⚠️  Modelo no encontrado.")
        
        self.model.eval()
        self.cap = None
        self.is_running = False
        self.prediction_buffer = deque(maxlen=Config.PREDICTION_BUFFER_SIZE)
        self.fps = 0
        self.last_time = time.time()
        self.hand_detected = False
    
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
    """Interfaz gráfica para reconocimiento en tiempo real con seguimiento de mano"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("Sistema de Reconocimiento LSC - USB Cali")
        self.root.geometry("1200x700")
        self.root.configure(bg='#1e1e1e')
        
        self.recognizer = RealtimeRecognizer()
        self.is_camera_on = False
        
        self.create_widgets()
        self.processing_thread = None
    
    def create_widgets(self):
        """Crea la interfaz gráfica"""
        # Frame principal
        main_frame = tk.Frame(self.root, bg='#1e1e1e')
        main_frame.pack(fill='both', expand=True, padx=20, pady=20)
        
        # Título
        title = tk.Label(
            main_frame,
            text="🤟 Sistema de Reconocimiento LSC",
            font=('Arial', 24, 'bold'),
            bg='#1e1e1e',
            fg='#00ff88'
        )
        title.pack(pady=(0, 10))
        
        # Subtítulo
        subtitle = tk.Label(
            main_frame,
            text="Universidad de San Buenaventura Cali - Procesamiento Digital de Imágenes",
            font=('Arial', 10),
            bg='#1e1e1e',
            fg='#888888'
        )
        subtitle.pack(pady=(0, 20))
        
        # Frame de controles
        control_frame = tk.Frame(main_frame, bg='#1e1e1e')
        control_frame.pack(pady=10)
        
        # Botón de cámara
        self.btn_camera = tk.Button(
            control_frame,
            text="▶ Iniciar Cámara",
            command=self.toggle_camera,
            bg='#00ff88',
            fg='#1e1e1e',
            font=('Arial', 12, 'bold'),
            padx=20,
            pady=10,
            relief='flat',
            cursor='hand2'
        )
        self.btn_camera.pack(side='left', padx=10)
        
        # Label de estado
        self.label_status = tk.Label(
            control_frame,
            text="Estado: Inactivo",
            font=('Arial', 11),
            bg='#1e1e1e',
            fg='#888888'
        )
        self.label_status.pack(side='left', padx=20)
        
        # Label de detección de mano
        self.label_hand_status = tk.Label(
            control_frame,
            text="Mano: No detectada",
            font=('Arial', 11),
            bg='#1e1e1e',
            fg='#ff8800'
        )
        self.label_hand_status.pack(side='left', padx=20)
        
        # Frame para video
        video_frame = tk.Frame(main_frame, bg='#2a2a2a', relief='solid', bd=2)
        video_frame.pack(pady=20)
        
        # Canvas para el video
        self.canvas = tk.Canvas(
            video_frame,
            width=640,
            height=480,
            bg='#000000',
            highlightthickness=0
        )
        self.canvas.pack(padx=5, pady=5)
        
        # Frame de resultados
        results_frame = tk.Frame(main_frame, bg='#2a2a2a', relief='solid', bd=2)
        results_frame.pack(pady=10, fill='x')
        
        results_title = tk.Label(
            results_frame,
            text="Predicción Actual",
            font=('Arial', 12, 'bold'),
            bg='#2a2a2a',
            fg='#00ff88'
        )
        results_title.pack(pady=(10, 5))
        
        # Label de predicción
        self.label_prediction = tk.Label(
            results_frame,
            text="---",
            font=('Arial', 48, 'bold'),
            bg='#2a2a2a',
            fg='#ffffff'
        )
        self.label_prediction.pack(pady=10)
        
        # Label de confianza
        self.label_confidence = tk.Label(
            results_frame,
            text="Confianza: ---%",
            font=('Arial', 14),
            bg='#2a2a2a',
            fg='#888888'
        )
        self.label_confidence.pack(pady=(0, 10))
        
        # Información adicional
        info_frame = tk.Frame(main_frame, bg='#1e1e1e')
        info_frame.pack(pady=10)
        
        self.label_fps = tk.Label(
            info_frame,
            text="FPS: 0.0",
            font=('Arial', 10),
            bg='#1e1e1e',
            fg='#888888'
        )
        self.label_fps.pack(side='left', padx=10)
        
        self.label_device = tk.Label(
            info_frame,
            text=f"Dispositivo: {Config.DEVICE}",
            font=('Arial', 10),
            bg='#1e1e1e',
            fg='#888888'
        )
        self.label_device.pack(side='left', padx=10)
        
        tracker_info = tk.Label(
            info_frame,
            text="🎯 Seguimiento automático activado",
            font=('Arial', 10),
            bg='#1e1e1e',
            fg='#00ff88'
        )
        tracker_info.pack(side='left', padx=10)
    
    def toggle_camera(self):
        """Inicia o detiene la cámara"""
        if not self.is_camera_on:
            self.recognizer.start_camera()
            self.is_camera_on = True
            self.btn_camera.config(text="⏸ Detener Cámara", bg='#ff4444')
            self.label_status.config(text="Estado: Ejecutando", fg='#00ff88')
            
            self.processing_thread = threading.Thread(target=self.process_video, daemon=True)
            self.processing_thread.start()
        else:
            self.recognizer.stop_camera()
            self.is_camera_on = False
            self.btn_camera.config(text="▶ Iniciar Cámara", bg='#00ff88')
            self.label_status.config(text="Estado: Inactivo", fg='#888888')
            self.label_prediction.config(text="---")
            self.label_confidence.config(text="Confianza: ---%")
            self.label_hand_status.config(text="Mano: No detectada", fg='#888888')
    
    def process_video(self):
        """Procesa el video en tiempo real con seguimiento de mano"""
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
            
            fps = self.recognizer.calculate_fps()
            
            # Dibujar en el frame
            display = frame.copy()
            h, w = display.shape[:2]
            
            # Dibujar bbox de seguimiento
            if bbox:
                x1, y1, x2, y2 = bbox
                
                # Color según confianza
                if conf >= Config.CONFIDENCE_THRESHOLD:
                    color = (0, 255, 136)  # Verde - buena predicción
                    thickness = 3
                else:
                    color = (0, 165, 255)  # Naranja - mano detectada pero baja confianza
                    thickness = 2
                
                # Dibujar rectángulo principal
                cv2.rectangle(display, (x1, y1), (x2, y2), color, thickness)
                
                # Dibujar esquinas decorativas
                corner_length = 20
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
                    label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
                )
                
                cv2.rectangle(display, (x1, y1 - label_h - 10), 
                            (x1 + label_w + 10, y1), color, -1)
                cv2.putText(display, label_text, (x1 + 5, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
            
            # Panel de información
            panel_height = 120
            cv2.rectangle(display, (0, 0), (w, panel_height), (0, 0, 0), -1)
            cv2.rectangle(display, (0, 0), (w, panel_height), (50, 50, 50), 2)
            
            # Estado de detección
            if bbox:
                status_text = "MANO DETECTADA"
                status_color = (0, 255, 136)
            else:
                status_text = "BUSCANDO MANO..."
                status_color = (136, 136, 255)
            
            cv2.putText(display, status_text, (20, 35),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
            
            # Predicción actual
            if conf >= Config.CONFIDENCE_THRESHOLD:
                pred_color = (0, 255, 136)
                status_icon = "✓"
            else:
                pred_color = (136, 136, 136)
                status_icon = "?"
            
            cv2.putText(display, f"Prediccion: {status_icon} {letter}", (20, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, pred_color, 2)
            cv2.putText(display, f"Confianza: {conf*100:.1f}%", (20, 100),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # FPS en esquina superior derecha
            cv2.putText(display, f"FPS: {fps:.1f}", (w - 120, 35),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Instrucciones
            if not bbox:
                instruction = "Coloque su mano frente a la camara"
                (inst_w, inst_h), _ = cv2.getTextSize(
                    instruction, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
                )
                cv2.putText(display, instruction, 
                           ((w - inst_w) // 2, h - 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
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
            
            # Actualizar labels de la GUI
            self.label_prediction.config(text=letter)
            
            if conf >= Config.CONFIDENCE_THRESHOLD:
                self.label_confidence.config(
                    text=f"Confianza: {conf*100:.1f}%",
                    fg='#00ff88'
                )
            else:
                self.label_confidence.config(
                    text=f"Confianza: {conf*100:.1f}% (Baja)",
                    fg='#ff8800'
                )
            
            self.label_fps.config(text=f"FPS: {fps:.1f}")
            
            # Estado de detección de mano
            if bbox:
                self.label_hand_status.config(
                    text="Mano: ✓ Detectada",
                    fg='#00ff88'
                )
            else:
                self.label_hand_status.config(
                    text="Mano: ✗ No detectada",
                    fg='#ff8800'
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
        print("\n⚠️  Modelo no encontrado. Debe entrenar el modelo primero.")
        print(f"Ejecute: python train.py")
        return
    
    print("\n🚀 Iniciando reconocimiento en tiempo real con seguimiento automático...\n")
    
    root = tk.Tk()
    app = LSCRecognizerGUI(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()


if __name__ == "__main__":
    run_realtime_recognition()