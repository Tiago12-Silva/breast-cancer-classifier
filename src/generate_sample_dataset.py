
#Gera um dataset sintético de exemplo para demonstração do sistema
#Este script cria imagens simuladas para testar o funcionamento do modelo

import os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import random

print("=" * 70)
print("GERANDO DATASET SINTÉTICO DE DEMONSTRAÇÃO")
print("=" * 70)

# Configurações
BASE_PATH = "../dataset"
NUM_PATIENTS = 10  # Número reduzido para demonstração
PATCHES_PER_PATIENT_CLASS_0 = 50  # Patches não-IDC por paciente
PATCHES_PER_PATIENT_CLASS_1 = 20  # Patches IDC por paciente
IMG_SIZE = 50

def generate_synthetic_patch(class_label, patient_id, x, y):
    """Gera um patch sintético que simula tecido histopatológico"""
    img = Image.new('RGB', (IMG_SIZE, IMG_SIZE))
    draw = ImageDraw.Draw(img)
    
    if class_label == 0:
        # Classe 0: Não-IDC (tecido mais uniforme, tons rosados)
        base_color = (random.randint(200, 240), random.randint(180, 220), random.randint(200, 230))
        img.paste(base_color, (0, 0, IMG_SIZE, IMG_SIZE))
        
        # Adicionar textura leve
        for _ in range(100):
            x_pos = random.randint(0, IMG_SIZE-1)
            y_pos = random.randint(0, IMG_SIZE-1)
            color_var = random.randint(-20, 20)
            pixel_color = tuple(max(0, min(255, c + color_var)) for c in base_color)
            draw.point((x_pos, y_pos), fill=pixel_color)
    
    else:
        # Classe 1: IDC (tecido mais irregular, núcleos escuros, mais heterogêneo)
        base_color = (random.randint(150, 200), random.randint(120, 180), random.randint(170, 210))
        img.paste(base_color, (0, 0, IMG_SIZE, IMG_SIZE))
        
        # Adicionar núcleos escuros (característico de células cancerosas)
        num_nuclei = random.randint(5, 15)
        for _ in range(num_nuclei):
            nucleus_x = random.randint(2, IMG_SIZE-3)
            nucleus_y = random.randint(2, IMG_SIZE-3)
            nucleus_size = random.randint(2, 5)
            nucleus_color = (random.randint(50, 100), random.randint(40, 90), random.randint(80, 130))
            draw.ellipse([nucleus_x-nucleus_size, nucleus_y-nucleus_size, 
                         nucleus_x+nucleus_size, nucleus_y+nucleus_size], 
                        fill=nucleus_color)
        
        # Adicionar mais textura irregular
        for _ in range(200):
            x_pos = random.randint(0, IMG_SIZE-1)
            y_pos = random.randint(0, IMG_SIZE-1)
            color_var = random.randint(-40, 40)
            pixel_color = tuple(max(0, min(255, c + color_var)) for c in base_color)
            draw.point((x_pos, y_pos), fill=pixel_color)
    
    # Aplicar filtro para suavizar
    img = img.filter(ImageFilter.GaussianBlur(radius=0.5))
    
    return img

# Criar estrutura de diretórios
os.makedirs(BASE_PATH, exist_ok=True)

total_images = 0
print(f"\nGerando imagens para {NUM_PATIENTS} pacientes...")
print(f"  - {PATCHES_PER_PATIENT_CLASS_0} patches classe 0 (não-IDC) por paciente")
print(f"  - {PATCHES_PER_PATIENT_CLASS_1} patches classe 1 (IDC) por paciente")
print()

for patient_idx in range(NUM_PATIENTS):
    patient_id = f"{10253 + patient_idx}_idx5"
    
    # Criar diretórios para o paciente
    patient_dir = os.path.join(BASE_PATH, str(10253 + patient_idx))
    class_0_dir = os.path.join(patient_dir, "0")
    class_1_dir = os.path.join(patient_dir, "1")
    
    os.makedirs(class_0_dir, exist_ok=True)
    os.makedirs(class_1_dir, exist_ok=True)
    
    # Gerar patches classe 0 (não-IDC)
    for i in range(PATCHES_PER_PATIENT_CLASS_0):
        x_coord = random.randint(0, 3000)
        y_coord = random.randint(0, 3000)
        filename = f"{patient_id}_x{x_coord}_y{y_coord}_class0.png"
        filepath = os.path.join(class_0_dir, filename)
        
        img = generate_synthetic_patch(0, patient_id, x_coord, y_coord)
        img.save(filepath)
        total_images += 1
    
    # Gerar patches classe 1 (IDC)
    for i in range(PATCHES_PER_PATIENT_CLASS_1):
        x_coord = random.randint(0, 3000)
        y_coord = random.randint(0, 3000)
        filename = f"{patient_id}_x{x_coord}_y{y_coord}_class1.png"
        filepath = os.path.join(class_1_dir, filename)
        
        img = generate_synthetic_patch(1, patient_id, x_coord, y_coord)
        img.save(filepath)
        total_images += 1
    
    print(f"✅ Paciente {patient_id}: {PATCHES_PER_PATIENT_CLASS_0 + PATCHES_PER_PATIENT_CLASS_1} imagens geradas")

print("\n" + "=" * 70)
print(f"✅ DATASET SINTÉTICO CRIADO COM SUCESSO!")
print(f"   Total de imagens: {total_images}")
print(f"   Classe 0 (não-IDC): {NUM_PATIENTS * PATCHES_PER_PATIENT_CLASS_0}")
print(f"   Classe 1 (IDC): {NUM_PATIENTS * PATCHES_PER_PATIENT_CLASS_1}")
print(f"   Localização: {os.path.abspath(BASE_PATH)}")
print("=" * 70)
print("\n⚠️  NOTA: Este é um dataset sintético para DEMONSTRAÇÃO apenas.")
print("   Para uso real, baixe o dataset completo do Kaggle.")
print("=" * 70)
