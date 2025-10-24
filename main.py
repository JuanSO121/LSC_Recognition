"""
Sistema de Reconocimiento LSC - Archivo Principal
Universidad de San Buenaventura Cali
Procesamiento Digital de Imágenes

Autor: Proyecto PDI
Descripción: Sistema de reconocimiento de Lengua de Señas Colombiana (LSC)
             usando técnicas avanzadas de procesamiento de imágenes y 
             Deep Learning con arquitecturas CNN.
"""

import torch
import numpy as np
import os

from config import Config
from train import train_model
from realtime_recognition import run_realtime_recognition


def print_header():
    """Imprime el encabezado del sistema"""
    print("\n" + "="*70)
    print(" 🤟 SISTEMA DE RECONOCIMIENTO LSC")
    print(" Universidad de San Buenaventura Cali")
    print(" Procesamiento Digital de Imágenes")
    print("="*70 + "\n")


def print_system_info():
    """Muestra información del sistema"""
    print("📋 Información del Sistema:")
    print("-" * 70)
    
    # Dispositivo
    if torch.cuda.is_available():
        print(f"✓ GPU Detectada: {torch.cuda.get_device_name(0)}")
        print(f"✓ CUDA Version: {torch.version.cuda}")
        print(f"✓ Memoria GPU: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        print("⚠️  Usando CPU (el entrenamiento será más lento)")
    
    print(f"✓ PyTorch Version: {torch.__version__}")
    print(f"✓ Dispositivo configurado: {Config.DEVICE}")
    
    # Dataset
    if os.path.exists(Config.DATASET_PATH):
        print(f"✓ Dataset encontrado: {Config.DATASET_PATH}")
    else:
        print(f"⚠️  Dataset no encontrado: {Config.DATASET_PATH}")
    
    # Modelo
    if os.path.exists(Config.MODEL_PATH):
        print(f"✓ Modelo entrenado encontrado: {Config.MODEL_PATH}")
    else:
        print(f"⚠️  Modelo no encontrado: {Config.MODEL_PATH}")
    
    print("-" * 70 + "\n")


def print_menu():
    """Imprime el menú principal"""
    print("📌 Opciones Disponibles:")
    print("-" * 70)
    print("  1. 🎓 Entrenar modelo")
    print("  2. 📹 Reconocimiento en tiempo real")
    print("  3. ℹ️  Información del sistema")
    print("  4. ⚙️  Configuración")
    print("  5. 🚪 Salir")
    print("-" * 70)


def show_configuration():
    """Muestra la configuración actual"""
    print("\n⚙️  Configuración Actual:")
    print("="*70)
    print(f"  Tamaño de imagen: {Config.IMG_SIZE}x{Config.IMG_SIZE}")
    print(f"  Canales: {Config.IMG_CHANNELS}")
    print(f"  Batch size: {Config.BATCH_SIZE}")
    print(f"  Épocas: {Config.EPOCHS}")
    print(f"  Learning rate: {Config.LEARNING_RATE}")
    print(f"  Weight decay: {Config.WEIGHT_DECAY}")
    print(f"  Umbral de confianza: {Config.CONFIDENCE_THRESHOLD}")
    print(f"  Buffer de predicción: {Config.PREDICTION_BUFFER_SIZE}")
    print(f"  Clases (letras): {len(Config.ALPHABET)}")
    print(f"  Alfabeto: {', '.join(Config.ALPHABET)}")
    print("="*70 + "\n")


def show_training_tips():
    """Muestra consejos para el entrenamiento"""
    print("\n💡 Consejos para el Entrenamiento:")
    print("-" * 70)
    print("  • Asegúrese de tener el dataset en la carpeta correcta")
    print("  • Recomendado: Mínimo 100 imágenes por clase")
    print("  • Use GPU para entrenamiento más rápido")
    print("  • El entrenamiento puede tomar varias horas")
    print("  • Se guardará el mejor modelo automáticamente")
    print("  • Early stopping activado para evitar overfitting")
    print("-" * 70 + "\n")


def show_realtime_tips():
    """Muestra consejos para reconocimiento en tiempo real"""
    print("\n💡 Consejos para Reconocimiento en Tiempo Real:")
    print("-" * 70)
    print("  • Asegúrese de tener buena iluminación")
    print("  • Coloque la mano dentro del recuadro verde")
    print("  • Mantenga la seña estable por 1-2 segundos")
    print("  • Evite fondos complejos o con movimiento")
    print("  • La confianza debe ser mayor a 65% para ser válida")
    print("  • Use fondo oscuro o uniforme para mejores resultados")
    print("-" * 70 + "\n")


def configure_environment():
    """Configura el entorno de ejecución"""
    # Semillas para reproducibilidad
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Optimizaciones CUDA
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False


def main():
    """Función principal del sistema"""
    configure_environment()
    print_header()
    print_system_info()
    
    while True:
        print_menu()
        
        try:
            opcion = input("\n👉 Seleccione una opción: ").strip()
            
            if opcion == "1":
                # Entrenar modelo
                print("\n" + "="*70)
                print("🎓 MODO ENTRENAMIENTO")
                print("="*70)
                
                if not os.path.exists(Config.DATASET_PATH):
                    print(f"\n❌ Error: Dataset no encontrado en '{Config.DATASET_PATH}'")
                    print("Por favor, coloque las imágenes en la carpeta correcta.")
                    input("\nPresione Enter para continuar...")
                    continue
                
                show_training_tips()
                
                confirm = input("¿Desea continuar con el entrenamiento? (s/n): ").strip().lower()
                if confirm == 's':
                    train_model()
                    print("\n✅ Entrenamiento finalizado!")
                    input("\nPresione Enter para continuar...")
                else:
                    print("\n❌ Entrenamiento cancelado.")
            
            elif opcion == "2":
                # Reconocimiento en tiempo real
                print("\n" + "="*70)
                print("📹 MODO RECONOCIMIENTO EN TIEMPO REAL")
                print("="*70)
                
                if not os.path.exists(Config.MODEL_PATH):
                    print(f"\n❌ Error: Modelo no encontrado en '{Config.MODEL_PATH}'")
                    print("Debe entrenar el modelo primero (Opción 1).")
                    input("\nPresione Enter para continuar...")
                    continue
                
                show_realtime_tips()
                
                confirm = input("¿Desea iniciar el reconocimiento? (s/n): ").strip().lower()
                if confirm == 's':
                    run_realtime_recognition()
                else:
                    print("\n❌ Reconocimiento cancelado.")
            
            elif opcion == "3":
                # Información del sistema
                print_system_info()
                input("\nPresione Enter para continuar...")
            
            elif opcion == "4":
                # Configuración
                show_configuration()
                input("\nPresione Enter para continuar...")
            
            elif opcion == "5":
                # Salir
                print("\n" + "="*70)
                print("👋 ¡Gracias por usar el Sistema de Reconocimiento LSC!")
                print("Universidad de San Buenaventura Cali")
                print("="*70 + "\n")
                break
            
            else:
                print("\n❌ Opción no válida. Por favor, seleccione una opción del 1 al 5.")
                input("\nPresione Enter para continuar...")
        
        except KeyboardInterrupt:
            print("\n\n⚠️  Interrupción detectada.")
            confirm = input("¿Desea salir del programa? (s/n): ").strip().lower()
            if confirm == 's':
                print("\n👋 ¡Hasta luego!\n")
                break
        
        except Exception as e:
            print(f"\n❌ Error inesperado: {e}")
            print("Por favor, reporte este error.")
            input("\nPresione Enter para continuar...")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ Error crítico: {e}")
        print("El programa se cerrará.")
        input("\nPresione Enter para salir...")