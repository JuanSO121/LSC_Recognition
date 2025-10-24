# Sistema de Reconocimiento de Lengua de Señas Colombiana (LSC)

## Universidad de San Buenaventura Cali
**Facultad de Ingeniería**  
**Curso:** Procesamiento Digital de Imágenes  
**Fecha:** 2025

---

## Descripción General

Este proyecto implementa un sistema de reconocimiento automático de letras del alfabeto de la Lengua de Señas Colombiana (LSC) utilizando técnicas de procesamiento digital de imágenes y redes neuronales convolucionales.

El sistema procesa imágenes de manos realizando señas, aplica técnicas de mejoramiento de imagen, y clasifica la seña en una de las 27 letras del alfabeto LSC (A-Z más NN).

---

## Estructura del Proyecto

```
proyecto_lsc/
│
├── config.py                    # Parámetros y configuración del sistema
├── preprocessing.py             # Técnicas de procesamiento de imágenes
├── augmentation.py             # Transformaciones de datos
├── dataset.py                  # Gestión del dataset
├── model.py                    # Arquitectura de la red neuronal
├── train.py                    # Entrenamiento del modelo
├── realtime_recognition.py     # Reconocimiento en tiempo real
├── hand_detector.py            # Detección automática de manos
├── main.py                     # Interfaz principal
│
├── dataset_combined/           # Imágenes de entrenamiento (no incluido)
│   ├── A/
│   ├── B/
│   └── ...
│
└── lsc_model_improved.pth      # Modelo entrenado (generado tras entrenamiento)
```

---

## Requisitos del Sistema

### Hardware Recomendado
- GPU NVIDIA con CUDA (opcional, pero mejora significativamente el rendimiento)
- 8GB RAM mínimo
- Cámara web para reconocimiento en tiempo real

### Software
- Python 3.8 o superior
- CUDA 11.x (si se usa GPU)

### Dependencias

Instalar con:
```bash
pip install torch torchvision opencv-python numpy pillow tqdm
```

Lista completa:
- PyTorch >= 1.12.0
- OpenCV (cv2) >= 4.5.0
- NumPy >= 1.21.0
- Pillow >= 8.0.0
- tqdm >= 4.62.0

---

## Instalación

1. Clonar o descargar el proyecto

2. Crear entorno virtual (recomendado):
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows
```

3. Instalar dependencias:
```bash
pip install -r requirements.txt
```

4. Verificar instalación de PyTorch con CUDA:
```bash
python -c "import torch; print(torch.cuda.is_available())"
```

---

## Preparación del Dataset

### Estructura del Dataset

Organizar las imágenes en la siguiente estructura:

```
dataset_combined/
├── A/
│   ├── img_001.jpg
│   ├── img_002.jpg
│   └── ...
├── B/
│   ├── img_001.jpg
│   └── ...
└── Z/
    └── ...
```

### Recomendaciones
- Mínimo 100 imágenes por clase
- Formato: JPG, PNG, JPEG
- Resolución original no importa (se redimensiona automáticamente)
- Incluir variedad de iluminación, ángulos y fondos
- Imágenes de diferentes personas

---

## Uso del Sistema

### Opción 1: Interfaz de Menú (Recomendado)

```bash
python main.py
```

El menú ofrece:
1. Entrenar modelo
2. Reconocimiento en tiempo real
3. Información del sistema
4. Configuración
5. Salir

### Opción 2: Comandos Directos

**Entrenar modelo:**
```bash
python train.py
```

**Reconocimiento en tiempo real:**
```bash
python realtime_recognition.py
```

---

## Entrenamiento

### Proceso de Entrenamiento

1. Ejecutar: `python train.py`

2. El sistema realiza:
   - Carga y división del dataset (75% entrenamiento, 15% validación, 10% test)
   - Balanceo de clases mediante pesos
   - Data augmentation automático
   - Entrenamiento con early stopping
   - Guardado del mejor modelo

3. Monitoreo en tiempo real:
   - Loss de entrenamiento y validación
   - Accuracy de entrenamiento y validación
   - Learning rate actual
   - Contador de early stopping

### Parámetros de Entrenamiento

Modificar en `config.py`:
```python
BATCH_SIZE = 64           # Tamaño del batch
EPOCHS = 100              # Épocas máximas
LEARNING_RATE = 0.0005    # Tasa de aprendizaje
WEIGHT_DECAY = 1e-4       # Regularización L2
```

### Early Stopping

El entrenamiento se detiene automáticamente si no hay mejora en 15 épocas consecutivas.

---

## Reconocimiento en Tiempo Real

### Iniciar Sistema

```bash
python realtime_recognition.py
```

### Características

**Detección Automática de Manos:**
- Segmentación por color de piel en espacio YCrCb
- Tracking temporal para suavizar detecciones
- Bounding box automático centrado en la mano

**Predicción:**
- Procesamiento en tiempo real (30+ FPS con GPU)
- Suavizado temporal de predicciones (buffer de 5 frames)
- Umbral de confianza: 65%
- Visualización de máscara de segmentación

### Consejos de Uso

- Usar fondo uniforme o oscuro
- Buena iluminación sin sombras fuertes
- Mantener la mano dentro del cuadro verde
- Realizar la seña de forma clara y mantenerla 1-2 segundos

---

## Técnicas de Procesamiento Digital de Imágenes

### Pipeline de Preprocesamiento

1. **Conversión a Escala de Grises**
   - Reduce dimensionalidad
   - Elimina información de color irrelevante

2. **Redimensionamiento**
   - Tamaño estándar: 128x128 píxeles
   - Interpolación Lanczos

3. **Filtrado Bilateral**
   - Reduce ruido gaussiano
   - Preserva bordes importantes

4. **Ecualización Adaptativa (CLAHE)**
   - Mejora contraste local
   - Tiles de 8x8 píxeles
   - Límite de amplificación: 2.0

5. **Normalización Robusta**
   - Usa percentiles 2% y 98%
   - Resistente a outliers

### Detección de Manos

1. **Conversión YCrCb**
   - Mejor separación de piel vs fondo

2. **Umbralización**
   - Rangos calibrados para tono de piel

3. **Operaciones Morfológicas**
   - Apertura: elimina ruido sal y pimienta
   - Cierre: rellena huecos internos
   - Dilatación: conecta regiones cercanas

4. **Análisis de Contornos**
   - Filtrado por área (5000-100000 píxeles)
   - Selección del contorno más grande

---

## Arquitectura del Modelo

### Red Neuronal Convolucional

**Bloques Convolucionales:**
- Bloque 1: 1 -> 64 canales
- Bloque 2: 64 -> 128 canales
- Bloque 3: 128 -> 256 canales
- Bloque 4: 256 -> 512 canales

**Características:**
- Batch Normalization en cada capa
- Dropout estratégico (0.2 a 0.5)
- MaxPooling 2x2
- Global Average Pooling
- 3 capas fully connected

**Parámetros Totales:** Aproximadamente 15 millones

### Optimización

- Optimizador: AdamW
- Loss: CrossEntropyLoss con label smoothing (0.1)
- Scheduler: ReduceLROnPlateau
- Gradient clipping: max_norm=1.0

---

## Resultados Esperados

### Métricas de Rendimiento

Con un dataset bien balanceado:
- Accuracy de entrenamiento: >95%
- Accuracy de validación: >90%
- Inferencia en tiempo real: 30+ FPS (GPU), 10+ FPS (CPU)

### Tiempo de Entrenamiento

- GPU (CUDA): 2-4 horas (100 épocas)
- CPU: 10-15 horas (100 épocas)

---

## Configuración Avanzada

### Modificar Parámetros

Editar `config.py`:

```python
class Config:
    # Imagen
    IMG_SIZE = 128              # Resolución de entrada
    
    # Entrenamiento
    BATCH_SIZE = 64             # Tamaño del batch
    EPOCHS = 100                # Épocas máximas
    LEARNING_RATE = 0.0005      # Learning rate inicial
    
    # Reconocimiento
    CONFIDENCE_THRESHOLD = 0.65  # Umbral de confianza
    PREDICTION_BUFFER_SIZE = 5   # Suavizado temporal
    
    # Rutas
    DATASET_PATH = "dataset_combined"
    MODEL_PATH = "lsc_model_improved.pth"
```

### Data Augmentation

Modificar en `augmentation.py`:
- Rotación: ±20 grados
- Traslación: ±15%
- Escala: 85%-115%
- Perspectiva: 20% distorsión
- Ruido gaussiano: std=0.02

---

## Solución de Problemas

### Error: "CUDA out of memory"
**Solución:** Reducir `BATCH_SIZE` en `config.py`

### Error: "Dataset not found"
**Solución:** Verificar que existe `dataset_combined/` con subcarpetas A-Z

### Accuracy muy baja (<50%)
**Causas posibles:**
- Dataset muy pequeño (aumentar número de imágenes)
- Clases muy desbalanceadas
- Learning rate muy alto

### FPS bajo en reconocimiento
**Solución:** 
- Usar GPU si está disponible
- Reducir `IMG_SIZE` a 64 o 96
- Cerrar otras aplicaciones

### Detección de manos no funciona
**Solución:**
- Mejorar iluminación
- Usar fondo uniforme
- Ajustar rangos de color en `hand_detector.py`

---

## Créditos y Referencias

### Técnicas Implementadas

Basado en conceptos de:
- Gonzalez & Woods - Digital Image Processing
- Redes Neuronales Convolucionales (LeCun et al.)
- CLAHE (Adaptive Histogram Equalization)
- Segmentación de piel en YCrCb

### Librerías Principales

- PyTorch: Framework de deep learning
- OpenCV: Procesamiento de imágenes
- NumPy: Operaciones numéricas

---

**Última actualización:** Octubre 2025