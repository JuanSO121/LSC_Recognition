"""
Sistema de Reconocimiento LSC - Modelo CNN
Arquitectura inspirada en ResNet y VGG
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config


class ImprovedLSCNet(nn.Module):
    """
    Red Neuronal Convolucional para clasificación de señas LSC.
    
    Utiliza capas convolucionales como filtros de correlación adaptativos
    que aprenden kernels óptimos mediante backpropagation. A diferencia
    de los filtros fijos (promedio, gaussiano, Laplaciano), la CNN
    aprende automáticamente los mejores filtros para la tarea.
    """
    
    def __init__(self, num_classes=len(Config.ALPHABET)):
        super(ImprovedLSCNet, self).__init__()
        
        # Bloque 1: Extracción de características de bajo nivel
        # Similar a filtros de detección de bordes y texturas básicas
        self.conv1 = nn.Conv2d(1, 64, 3, padding=1)  # 64 kernels de 3x3
        self.bn1 = nn.BatchNorm2d(64)  # Normalización para estabilidad
        self.conv2 = nn.Conv2d(64, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool1 = nn.MaxPool2d(2)  # Submuestreo (downsampling) 2x
        self.drop1 = nn.Dropout2d(0.2)  # Regularización
        
        # Bloque 2: Características de nivel medio
        # Detecta patrones más complejos combinando bordes y texturas
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 128, 3, padding=1)
        self.bn4 = nn.BatchNorm2d(128)
        self.pool2 = nn.MaxPool2d(2)  # Reduce resolución espacial
        self.drop2 = nn.Dropout2d(0.25)
        
        # Bloque 3: Características de alto nivel
        # Detecta formas y estructuras complejas de la mano
        self.conv5 = nn.Conv2d(128, 256, 3, padding=1)
        self.bn5 = nn.BatchNorm2d(256)
        self.conv6 = nn.Conv2d(256, 256, 3, padding=1)
        self.bn6 = nn.BatchNorm2d(256)
        self.pool3 = nn.MaxPool2d(2)
        self.drop3 = nn.Dropout2d(0.3)
        
        # Bloque 4: Características abstractas
        # Representa conceptos de alto nivel específicos de cada seña
        self.conv7 = nn.Conv2d(256, 512, 3, padding=1)
        self.bn7 = nn.BatchNorm2d(512)
        self.pool4 = nn.MaxPool2d(2)
        self.drop4 = nn.Dropout2d(0.3)
        
        # Global Average Pooling: reduce cada mapa de características a un valor
        # Similar a filtro promedio global, reduce dimensionalidad espacial
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # Clasificador: capas completamente conectadas
        # Toman las características extraídas y las mapean a clases
        self.fc1 = nn.Linear(512, 512)
        self.bn_fc1 = nn.BatchNorm1d(512)
        self.drop_fc1 = nn.Dropout(0.5)
        
        self.fc2 = nn.Linear(512, 256)
        self.bn_fc2 = nn.BatchNorm1d(256)
        self.drop_fc2 = nn.Dropout(0.4)
        
        self.fc3 = nn.Linear(256, num_classes)  # Capa de salida
        
        # Inicialización de pesos para convergencia rápida
        self._initialize_weights()
    
    def _initialize_weights(self):
        """
        se inicializan los pesos con ReLU ()
        - Xavier para capas lineales: distribución uniforme de gradientes
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # He initialization para convoluciones con ReLU
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                # Xavier initialization para capas lineales
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        Propagación hacia adelante (forward pass).
        
        La entrada pasa por múltiples etapas de:
        1. Convolución (operación de correlación con kernels aprendidos)
        2. Normalización (estabiliza distribución de activaciones)
        3. Activación ReLU (no linealidad)
        4. Pooling (submuestreo, reduce dimensión espacial)
        5. Dropout (regularización, previene sobreajuste)
        """
        # Bloque 1: 128x128 -> 64x64
        x = F.relu(self.bn1(self.conv1(x)))  # Convolución + normalización + ReLU
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool1(x)  # MaxPooling: operación de vecindad (filtro máximo)
        x = self.drop1(x)
        
        # Bloque 2: 64x64 -> 32x32
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.pool2(x)
        x = self.drop2(x)
        
        # Bloque 3: 32x32 -> 16x16
        x = F.relu(self.bn5(self.conv5(x)))
        x = F.relu(self.bn6(self.conv6(x)))
        x = self.pool3(x)
        x = self.drop3(x)
        
        # Bloque 4: 16x16 -> 8x8
        x = F.relu(self.bn7(self.conv7(x)))
        x = self.pool4(x)
        x = self.drop4(x)
        
        # Global pooling: 8x8 -> 1x1 (filtro promedio adaptativo)
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)  # Flatten para capas densas
        
        # Clasificador fully connected
        x = F.relu(self.bn_fc1(self.fc1(x)))
        x = self.drop_fc1(x)
        
        x = F.relu(self.bn_fc2(self.fc2(x)))
        x = self.drop_fc2(x)
        
        x = self.fc3(x)  # Logits (sin activación, se aplica softmax después)
        
        return x