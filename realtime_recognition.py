"""
Sistema de Reconocimiento LSC - Reconocimiento en Tiempo Real
Interfaz gráfica con procesamiento de video en vivo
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
from hand_detector import HandDetector


class RealtimeRecognizer:
    """Reconocedor en tiempo real con suavizado de predicciones"""
    
    def __init__(self, model_path=Config.MODEL_PATH):
        self.device = Config.DEVICE
        
        self.model = ImprovedLSCNet().to(self.device)
        self.hand_detector = HandDetector()  # Detector automático de manos
        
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
        Si bbox es None, usa el frame completo
        Retorna: (letra, confianza, probabilidades)
        """
        # Si hay bbox, recortar la región de interés
        if bbox is not None:
            x1, y1, x2, y2 = bbox
            roi = frame[y1:y2, x1:x2]
            if roi.size == 0:
                return "?", 0.0, np.zeros(len(Config.ALPHABET))
        else:
            roi = frame
        
        # Preprocesar con pipeline completo
        processed = ImagePreprocessor.preprocess(roi)
        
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
        self.fps = 0.9 * self.fps + 0.1 * fps  # Suavizado
        return self.fps


class LSCRecognizerGUI:
    """Interfaz gráfica para reconocimiento en tiempo real"""
    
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
    
    def process_video(self):
        """Procesa el video en tiempo real"""
        while self.is_camera_on and self.recognizer.cap and self.recognizer.cap.isOpened():
            ret, frame = self.recognizer.cap.read()
            if not ret:
                break
            
            # Predicción
            letter, conf, probs = self.recognizer.predict_frame(frame)
            fps = self.recognizer.calculate_fps()
            
            # Dibujar en el frame
            display = frame.copy()
            
            # ROI (región de interés)
            h, w = display.shape[:2]
            roi_size = 300
            x1 = (w - roi_size) // 2
            y1 = (h - roi_size) // 2
            x2 = x1 + roi_size
            y2 = y1 + roi_size
            
            # Dibujar ROI
            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 136), 2)
            
            # Mostrar predicción en el frame
            if conf >= Config.CONFIDENCE_THRESHOLD:
                color = (0, 255, 136)  # Verde
                status = "✓"
            else:
                color = (136, 136, 136)  # Gris
                status = "?"
            
            # Fondo para el texto
            cv2.rectangle(display, (10, 10), (250, 100), (0, 0, 0), -1)
            cv2.rectangle(display, (10, 10), (250, 100), color, 2)
            
            # Texto (FONT_HERSHEY_SIMPLEX con grosor 4 simula bold)
            cv2.putText(display, f"{status} {letter}", (20, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 4)
            cv2.putText(display, f"{conf*100:.1f}%", (20, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # FPS
            cv2.putText(display, f"FPS: {fps:.1f}", (w - 120, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Convertir para mostrar en canvas
            display_rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(display_rgb)
            imgtk = ImageTk.PhotoImage(image=img_pil)
            
            # Actualizar canvas
            try:
                self.canvas.create_image(0, 0, anchor='nw', image=imgtk)
                self.canvas.imgtk = imgtk  # Prevenir garbage collection
            except Exception:
                pass
            
            # Actualizar labels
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
            
            # Delay para UI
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
    
    print("\n🚀 Iniciando reconocimiento en tiempo real...\n")
    
    root = tk.Tk()
    app = LSCRecognizerGUI(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()


if __name__ == "__main__":
    run_realtime_recognition()