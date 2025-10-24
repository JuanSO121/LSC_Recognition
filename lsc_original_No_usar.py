"""
Sistema de Reconocimiento LSC - 
Procesamiento de Imágenes Digitales
Universidad de San Buenaventura Cali

Mejoras aplicadas:
- Ecualización de histograma (dominio espacial)
- Filtrado de ruido gaussiano
- Normalización robusta
- Data augmentation 
- Arquitectura CNN 
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
import os
from pathlib import Path
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import threading
from collections import deque, Counter
import time
from tqdm import tqdm

# ============================================================================
# FUNCIONES TOP-LEVEL (PICKLABLES) PARA TRANSFORMACIONES
# ============================================================================

def add_gaussian_noise(tensor, std=0.02):
    """Agrega ruido gaussiano leve al tensor (espera torch.Tensor)."""
    # torch.randn_like preserva shape y device
    return tensor + torch.randn_like(tensor) * std

def clamp_tensor(tensor):
    """Clamp entre 0 y 1."""
    return torch.clamp(tensor, 0, 1)

def identity_transform(tensor):
    """Transformación identidad (útil para validación)."""
    return tensor

# ============================================================================
# CONFIGURACIÓN 
# ============================================================================

class Config:
    IMG_SIZE = 128  # Reducido para mayor eficiencia
    IMG_CHANNELS = 1
    
    BATCH_SIZE = 64  # Aumentado para mejor gradiente
    EPOCHS = 100
    LEARNING_RATE = 0.0005  # Reducido para mejor convergencia
    WEIGHT_DECAY = 1e-4
    VALIDATION_SPLIT = 0.15
    TEST_SPLIT = 0.10
    
    CONFIDENCE_THRESHOLD = 0.65
    PREDICTION_BUFFER_SIZE = 5
    
    DATASET_PATH = "dataset_combined"
    MODEL_PATH = "lsc_model_improved.pth"
    
    ALPHABET = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 
                'K', 'L', 'M', 'N', 'NN', 'O', 'P', 'Q', 'R', 'S', 
                'T', 'U', 'V', 'W', 'X', 'Y', 'Z']
    
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ============================================================================
# PREPROCESAMIENTO CON TÉCNICAS DE PDI
# ============================================================================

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


# ============================================================================
# AUGMENTACIÓN AVANZADA (USANDO FUNCIONES TOP-LEVEL)
# ============================================================================

class AdvancedAugmentation:
    """Augmentación basada en transformaciones espaciales"""
    
    @staticmethod
    def get_train_transforms():
        # Nota: asumimos torchvision que soporta transforms sobre tensores
        return transforms.Compose([
            transforms.RandomRotation(20, fill=0),
            transforms.RandomAffine(
                degrees=0,
                translate=(0.15, 0.15),
                scale=(0.85, 1.15),
                fill=0
            ),
            transforms.RandomPerspective(distortion_scale=0.2, p=0.5, fill=0),
            transforms.Lambda(add_gaussian_noise),  # función top-level picklable
            transforms.Lambda(clamp_tensor)
        ])
    
    @staticmethod
    def get_val_transforms():
        # No augmentación en validación, pero devolvemos un transform picklable
        return transforms.Compose([
            transforms.Lambda(identity_transform)
        ])


# ============================================================================
# DATASET  CON BALANCEO
# ============================================================================

class LSCDataset(Dataset):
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
            processed = ImagePreprocessor.preprocess(image)  # float32, values roughly in [0,1]
            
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


# ============================================================================
# ARQUITECTURA CNN MEJORADA
# ============================================================================

class ImprovedLSCNet(nn.Module):
    """
    Arquitectura  inspirada en ResNet y VGG
    - Bloques residuales
    - Batch Normalization
    - Dropout estratégico
    """
    
    def __init__(self, num_classes=len(Config.ALPHABET)):
        super(ImprovedLSCNet, self).__init__()
        
        # Bloque 1: Extracción inicial
        self.conv1 = nn.Conv2d(1, 64, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool1 = nn.MaxPool2d(2)
        self.drop1 = nn.Dropout2d(0.2)
        
        # Bloque 2: Características intermedias
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 128, 3, padding=1)
        self.bn4 = nn.BatchNorm2d(128)
        self.pool2 = nn.MaxPool2d(2)
        self.drop2 = nn.Dropout2d(0.25)
        
        # Bloque 3: Características profundas
        self.conv5 = nn.Conv2d(128, 256, 3, padding=1)
        self.bn5 = nn.BatchNorm2d(256)
        self.conv6 = nn.Conv2d(256, 256, 3, padding=1)
        self.bn6 = nn.BatchNorm2d(256)
        self.pool3 = nn.MaxPool2d(2)
        self.drop3 = nn.Dropout2d(0.3)
        
        # Bloque 4: Características de alto nivel
        self.conv7 = nn.Conv2d(256, 512, 3, padding=1)
        self.bn7 = nn.BatchNorm2d(512)
        self.pool4 = nn.MaxPool2d(2)
        self.drop4 = nn.Dropout2d(0.3)
        
        # Global Average Pooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # Clasificador
        self.fc1 = nn.Linear(512, 512)
        self.bn_fc1 = nn.BatchNorm1d(512)
        self.drop_fc1 = nn.Dropout(0.5)
        
        self.fc2 = nn.Linear(512, 256)
        self.bn_fc2 = nn.BatchNorm1d(256)
        self.drop_fc2 = nn.Dropout(0.4)
        
        self.fc3 = nn.Linear(256, num_classes)
        
        # Inicialización de pesos
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # Bloque 1
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool1(x)
        x = self.drop1(x)
        
        # Bloque 2
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.pool2(x)
        x = self.drop2(x)
        
        # Bloque 3
        x = F.relu(self.bn5(self.conv5(x)))
        x = F.relu(self.bn6(self.conv6(x)))
        x = self.pool3(x)
        x = self.drop3(x)
        
        # Bloque 4
        x = F.relu(self.bn7(self.conv7(x)))
        x = self.pool4(x)
        x = self.drop4(x)
        
        # Global pooling
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        
        # Clasificador
        x = F.relu(self.bn_fc1(self.fc1(x)))
        x = self.drop_fc1(x)
        
        x = F.relu(self.bn_fc2(self.fc2(x)))
        x = self.drop_fc2(x)
        
        x = self.fc3(x)
        
        return x


# ============================================================================
# ENTRENAMIENTO CON TÉCNICAS AVANZADAS
# ============================================================================

class ImprovedTrainer:
    def __init__(self, model, train_loader, val_loader, device, class_weights=None):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        
        # Optimizador AdamW con weight decay
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=Config.LEARNING_RATE,
            weight_decay=Config.WEIGHT_DECAY,
            betas=(0.9, 0.999)
        )
        
        # Scheduler: Reduce LR cuando accuracy se estanca
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, 
            mode='max',  # Monitoreamos accuracy (queremos maximizar)
            factor=0.5, 
            patience=7,
            min_lr=1e-6,
            verbose=True
        )
        
        # Loss con pesos de clase para balancear
        if class_weights is not None:
            class_weights = class_weights.to(device)
        self.criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
        
        # Early stopping
        self.best_val_acc = 0.0
        self.patience = 15
        self.patience_counter = 0
        self.early_stop = False
        
        # Historial
        self.history = {
            'train_loss': [], 'train_acc': [],
            'val_loss': [], 'val_acc': []
        }
    
    def train_epoch(self):
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc='Training', leave=False)
        
        for images, labels in pbar:
            images, labels = images.to(self.device), labels.to(self.device)
            
            # Forward
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            # Backward
            loss.backward()
            
            # Gradient clipping para estabilidad
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            # Métricas
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
        
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def validate(self):
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in tqdm(self.val_loader, desc='Validation', leave=False):
                images, labels = images.to(self.device), labels.to(self.device)
                
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        epoch_loss = running_loss / len(self.val_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def train(self, num_epochs):
        print("\n" + "="*70)
        print("🚀 ENTRENAMIENTO  - PROCESAMIENTO DIGITAL DE IMÁGENES")
        print("="*70)
        print(f"📊 Parámetros del modelo: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"🔧 Learning Rate: {Config.LEARNING_RATE}")
        print(f"⏱️  Early Stopping: {self.patience} épocas\n")
        
        for epoch in range(num_epochs):
            print(f"\n{'='*70}")
            print(f"Época {epoch+1}/{num_epochs}")
            print('='*70)
            
            # Entrenar
            train_loss, train_acc = self.train_epoch()
            
            # Validar
            val_loss, val_acc = self.validate()
            
            # Actualizar scheduler basado en accuracy
            self.scheduler.step(val_acc)
            
            # Guardar historial
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            
            # Early stopping
            if val_acc > self.best_val_acc:
                improvement = val_acc - self.best_val_acc
                self.best_val_acc = val_acc
                self.patience_counter = 0
                
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_acc': val_acc,
                    'train_acc': train_acc,
                    'history': self.history
                }, Config.MODEL_PATH)
                
                print(f"\n✅ Mejor modelo guardado! (mejora: +{improvement:.2f}%)")
            else:
                self.patience_counter += 1
                print(f"\n⏳ Sin mejora: {self.patience_counter}/{self.patience}")
                
                if self.patience_counter >= self.patience:
                    print(f"\n🛑 Early stopping activado")
                    self.early_stop = True
            
            # Mostrar métricas
            current_lr = self.optimizer.param_groups[0]['lr']
            print(f"\n📈 Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"📉 Val Loss: {val_loss:.4f}   | Val Acc: {val_acc:.2f}%")
            print(f"🎯 Best Val Acc: {self.best_val_acc:.2f}%")
            print(f"⚙️  Learning Rate: {current_lr:.6f}")
            
            if self.early_stop:
                break
        
        print(f"\n{'='*70}")
        print(f"✅ ENTRENAMIENTO COMPLETADO")
        print(f"{'='*70}")
        print(f"🏆 Mejor Accuracy Validación: {self.best_val_acc:.2f}%")
        print(f"📊 Épocas ejecutadas: {epoch+1}/{num_epochs}\n")


# ============================================================================
# PREPARACIÓN DE DATOS CON BALANCEO
# ============================================================================

def prepare_dataset_balanced():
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


# ============================================================================
# RECONOCIMIENTO EN TIEMPO REAL
# ============================================================================

class RealtimeRecognizer:
    def __init__(self, model_path=Config.MODEL_PATH):
        self.device = Config.DEVICE
        
        self.model = ImprovedLSCNet().to(self.device)
        
        if os.path.exists(model_path):
            print(f"📦 Cargando modelo  desde {model_path}")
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
        self.cap = cv2.VideoCapture(camera_index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.is_running = True
    
    def stop_camera(self):
        self.is_running = False
        if self.cap:
            self.cap.release()
    
    def predict_frame(self, frame):
        # Preprocesar con pipeline completo
        processed = ImagePreprocessor.preprocess(frame)
        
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
        current_time = time.time()
        fps = 1 / (current_time - self.last_time + 1e-6)
        self.last_time = current_time
        self.fps = 0.9 * self.fps + 0.1 * fps  # Suavizado
        return self.fps


# ============================================================================
# GUI (mantiene la estructura original)
# ============================================================================

class LSCRecognizerGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("LSC Recognition")
        self.root.geometry("1200x700")
        self.root.configure(bg='#1e1e1e')
        
        self.recognizer = RealtimeRecognizer()
        self.is_camera_on = False
        
        self.create_widgets()
        self.processing_thread = None
    
    def create_widgets(self):
        # Implementación simple de interfaz para poder correr
        # Puedes reemplazar por tu GUI original si la tienes
        self.frame = ttk.Frame(self.root)
        self.frame.pack(padx=10, pady=10, fill='both', expand=True)
        
        self.btn_camera = tk.Button(self.frame, text="▶ Iniciar Cámara", command=self.toggle_camera, bg='#00ff88')
        self.btn_camera.pack(pady=10)
        
        self.label_status = tk.Label(self.frame, text="Estado: Inactivo", bg='#1e1e1e', fg='white')
        self.label_status.pack(pady=5)
        
        self.canvas = tk.Canvas(self.frame, width=640, height=480, bg='black')
        self.canvas.pack(pady=10)
    
    def toggle_camera(self):
        if not self.is_camera_on:
            self.recognizer.start_camera()
            self.is_camera_on = True
            self.btn_camera.config(text="⏸ Detener", bg='#ff4444')
            self.label_status.config(text="Estado: Ejecutando")
            
            self.processing_thread = threading.Thread(target=self.process_video, daemon=True)
            self.processing_thread.start()
        else:
            self.recognizer.stop_camera()
            self.is_camera_on = False
            self.btn_camera.config(text="▶ Iniciar Cámara", bg='#00ff88')
            self.label_status.config(text="Estado: Inactivo")
    
    def process_video(self):
        while self.is_camera_on and self.recognizer.cap and self.recognizer.cap.isOpened():
            ret, frame = self.recognizer.cap.read()
            if not ret:
                break
            
            # Mostrar frame original pequeño en canvas (convertir BGR->RGB)
            display = cv2.resize(frame, (640, 480))
            display_rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(display_rgb)
            imgtk = ImageTk.PhotoImage(image=img_pil)
            
            # Actualizar canvas en hilo principal
            try:
                self.canvas.create_image(0, 0, anchor='nw', image=imgtk)
                # prevenir que imggtk sea recolectado por GC
                self.canvas.imgtk = imgtk
            except Exception:
                pass
            
            # Predicción (usa pipeline interno)
            letter, conf, probs = self.recognizer.predict_frame(frame)
            
            # Actualizar etiqueta de estado
            self.label_status.config(text=f"Predicción: {letter} ({conf*100:.1f}%) | FPS: {self.recognizer.calculate_fps():.1f}")
            
            # ligero delay para UI
            time.sleep(0.01)
    
    def on_closing(self):
        if self.is_camera_on:
            self.recognizer.stop_camera()
        self.root.destroy()


# ============================================================================
# FUNCIONES PRINCIPALES
# ============================================================================

def train_model():
    print("\n🚀 ENTRENAMIENTO CON PROCESAMIENTO DIGITAL \n")
    
    # Preparar dataset con balanceo
    train_data, val_data, _, class_weights = prepare_dataset_balanced()
    
    # Crear datasets
    train_dataset = LSCDataset(
        train_data, 
        transform=AdvancedAugmentation.get_train_transforms()
    )
    val_dataset = LSCDataset(
        val_data, 
        transform=AdvancedAugmentation.get_val_transforms()
    )
    
    # DataLoaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=Config.BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True
    )
    
    # Modelo 
    model = ImprovedLSCNet()
    
    # Entrenar
    trainer = ImprovedTrainer(model, train_loader, val_loader, Config.DEVICE, class_weights)
    trainer.train(Config.EPOCHS)


def main():
    print("\n" + "="*70)
    print(" LSC RECOGNITION - SISTEMA ")
    print(" Procesamiento Digital de Imágenes Aplicado")
    print("="*70 + "\n")
    
    print("1. Entrenar modelo ")
    print("2. Reconocimiento en tiempo real")
    print("3. Salir")
    
    opt = input("\nOpción: ").strip()
    
    if opt == "1":
        train_model()
    elif opt == "2":
        if not os.path.exists(Config.MODEL_PATH):
            print("\n⚠️  Modelo no encontrado. Entrenar primero.")
            return
        
        root = tk.Tk()
        app = LSCRecognizerGUI(root)
        root.protocol("WM_DELETE_WINDOW", app.on_closing)
        root.mainloop()
    elif opt == "3":
        print("\n👋 ¡Hasta luego!")


if __name__ == "__main__":
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        print(f"✓ GPU Detectada: {torch.cuda.get_device_name(0)}")
        print(f"✓ CUDA Version: {torch.version.cuda}")
    else:
        print("⚠️  Usando CPU (entrenamiento será más lento)")
    
    # Configurar semilla para reproducibilidad
    torch.manual_seed(42)
    np.random.seed(42)
    
    main()
