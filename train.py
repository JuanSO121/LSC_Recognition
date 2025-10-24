"""
Sistema de Reconocimiento LSC - Entrenamiento
Entrenamiento con técnicas avanzadas de optimización
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import Config
from dataset import LSCDataset, prepare_dataset_balanced
from augmentation import AdvancedAugmentation
from model import ImprovedLSCNet


class ImprovedTrainer:
    """Gestor de entrenamiento con técnicas avanzadas"""
    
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
        """Entrena una época completa"""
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
        """Valida el modelo"""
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
        """Ejecuta el ciclo completo de entrenamiento"""
        print("\n" + "="*70)
        print("🚀 ENTRENAMIENTO - PROCESAMIENTO DIGITAL DE IMÁGENES")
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


def train_model():
    """Función principal de entrenamiento"""
    print("\n🚀 ENTRENAMIENTO CON PROCESAMIENTO DIGITAL DE IMÁGENES\n")
    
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


if __name__ == "__main__":
    import numpy as np
    
    # Configurar para reproducibilidad
    torch.manual_seed(42)
    np.random.seed(42)
    
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        print(f"✓ GPU Detectada: {torch.cuda.get_device_name(0)}")
        print(f"✓ CUDA Version: {torch.version.cuda}")
    else:
        print("⚠️  Usando CPU (entrenamiento será más lento)")
    
    train_model()