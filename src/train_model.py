#Treinamento de Modelo para Classificação de Histopatologia de Câncer de Mama
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import joblib
from tqdm import tqdm
import glob

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BATCH_SIZE = 32
EPOCHS = 20
IMG_SIZE = 50  # Dataset original usa 50x50
LEARNING_RATE = 0.0001

# Classes: 0 = Não-IDC, 1 = IDC (Invasive Ductal Carcinoma)
CLASSES = {
    'non_idc': 0,
    'idc': 1
}

CLASS_NAMES = list(CLASSES.keys())

print("=" * 70)
print("TREINAMENTO - Classificador de Histopatologia de Câncer de Mama")
print("=" * 70)
print(f"Dispositivo: {DEVICE}")
print(f"Classes: {CLASS_NAMES}")
print(f"  0 = Não-IDC (tecido normal/benigno)")
print(f"  1 = IDC (Carcinoma Ductal Invasivo)")
print("=" * 70)

# Criar diretório para salvar resultados
os.makedirs('../generated', exist_ok=True)

# Carregar dataset
print("\n📂 Carregando dataset...")
dataset_path = "../dataset"

# Buscar todas as imagens
all_images = []
for patient_dir in glob.glob(os.path.join(dataset_path, "*")):
    if os.path.isdir(patient_dir):
        patient_id = os.path.basename(patient_dir)
        
        # Classe 0 (não-IDC)
        class_0_dir = os.path.join(patient_dir, "0")
        if os.path.exists(class_0_dir):
            for img_file in glob.glob(os.path.join(class_0_dir, "*.png")):
                all_images.append({
                    'image_path': img_file,
                    'patient_id': patient_id,
                    'label': 0,
                    'class_name': 'non_idc'
                })
        
        # Classe 1 (IDC)
        class_1_dir = os.path.join(patient_dir, "1")
        if os.path.exists(class_1_dir):
            for img_file in glob.glob(os.path.join(class_1_dir, "*.png")):
                all_images.append({
                    'image_path': img_file,
                    'patient_id': patient_id,
                    'label': 1,
                    'class_name': 'idc'
                })

df = pd.DataFrame(all_images)

print(f"\n✅ Total de imagens carregadas: {len(df)}")
print("\n📊 Distribuição das classes:")
print(df['class_name'].value_counts())
print(f"\n   Não-IDC: {len(df[df['label']==0])} imagens")
print(f"   IDC: {len(df[df['label']==1])} imagens")

# Split dos dados (70% treino, 15% validação, 15% teste)
train_df, temp_df = train_test_split(df, test_size=0.3, stratify=df['label'], random_state=42)
val_df, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df['label'], random_state=42)

print("\n📊 Split dos dados:")
print(f"   Treino: {len(train_df)} ({len(train_df)/len(df)*100:.1f}%)")
print(f"   Validação: {len(val_df)} ({len(val_df)/len(df)*100:.1f}%)")
print(f"   Teste: {len(test_df)} ({len(test_df)/len(df)*100:.1f}%)")

# Dataset personalizado
class BreastCancerDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        img_path = self.df.loc[idx, 'image_path']
        image = Image.open(img_path).convert('RGB')
        label = self.df.loc[idx, 'label']
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

# Transformações de dados
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Criar datasets e dataloaders
train_dataset = BreastCancerDataset(train_df, transform=train_transform)
val_dataset = BreastCancerDataset(val_df, transform=val_transform)
test_dataset = BreastCancerDataset(test_df, transform=val_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print("\n🔧 Criando modelo...")

def create_model(num_classes=2):
    #Cria modelo ResNet50 pré-treinado com Transfer Learning
    model = models.resnet50(pretrained=True)
    
    # Congelar camadas pré-treinadas
    for param in model.parameters():
        param.requires_grad = False
    
    # Substituir camada final
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(num_features, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, num_classes)
    )
    
    return model

model = create_model(num_classes=len(CLASSES))
model = model.to(DEVICE)

print("   Modelo: ResNet50 com Transfer Learning")
print(f"   Parâmetros treináveis: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

# Calcular pesos das classes para lidar com desbalanceamento
class_counts = df['label'].value_counts().sort_index()
class_weights = 1.0 / torch.tensor([class_counts[i] for i in range(len(CLASSES))], dtype=torch.float)
class_weights = class_weights / class_weights.sum() * len(CLASSES)
class_weights = class_weights.to(DEVICE)

print(f"\n⚖️  Pesos das classes (para balanceamento):")
print(f"   Não-IDC: {class_weights[0]:.4f}")
print(f"   IDC: {class_weights[1]:.4f}")

criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.5)

def train_epoch(model, loader, criterion, optimizer):
    #Treina o modelo por uma época
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for images, labels in tqdm(loader, desc="Treinando"):
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    
    return running_loss / len(loader), 100. * correct / total

def validate(model, loader, criterion):
    #Valida o modelo
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Validando"):
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    return running_loss / len(loader), 100. * correct / total

print("\n" + "=" * 70)
print("🚀 INICIANDO TREINAMENTO")
print("=" * 70)

history = {
    'train_loss': [], 'train_acc': [],
    'val_loss': [], 'val_acc': []
}

best_val_acc = 0.0

for epoch in range(EPOCHS):
    print(f"\n{'='*70}")
    print(f"Epoch {epoch+1}/{EPOCHS}")
    print(f"{'='*70}")
    
    train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer)
    val_loss, val_acc = validate(model, val_loader, criterion)
    
    scheduler.step(val_loss)
    
    history['train_loss'].append(train_loss)
    history['train_acc'].append(train_acc)
    history['val_loss'].append(val_loss)
    history['val_acc'].append(val_acc)
    
    print("\n📊 Resultados:")
    print(f"   Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
    print(f"   Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
    
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), '../generated/breast_cancer_model_best.pth')
        print(f"   ✅ Melhor modelo salvo! (Val Acc: {val_acc:.2f}%)")

print("\n" + "=" * 70)
print("🎯 AVALIAÇÃO FINAL NO CONJUNTO DE TESTE")
print("=" * 70)

# Carregar melhor modelo
model.load_state_dict(torch.load('../generated/breast_cancer_model_best.pth'))
model.eval()

all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in tqdm(test_loader, desc="Testando"):
        images = images.to(DEVICE)
        outputs = model(images)
        _, predicted = outputs.max(1)
        
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.numpy())

print("\n📋 RELATÓRIO DE CLASSIFICAÇÃO:")
print(classification_report(all_labels, all_preds, target_names=CLASS_NAMES))

# Matriz de confusão
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Não-IDC', 'IDC'], yticklabels=['Não-IDC', 'IDC'])
plt.title('Matriz de Confusão - Classificador de Câncer de Mama', fontsize=14, fontweight='bold')
plt.ylabel('Verdadeiro', fontsize=12)
plt.xlabel('Predito', fontsize=12)
plt.tight_layout()
plt.savefig('../generated/confusion_matrix.png', dpi=300, bbox_inches='tight')
print("\n✅ Matriz de confusão salva: generated/confusion_matrix.png")

# Gráficos de histórico de treinamento
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

axes[0].plot(history['train_loss'], label='Train Loss', linewidth=2)
axes[0].plot(history['val_loss'], label='Val Loss', linewidth=2)
axes[0].set_xlabel('Epoch', fontsize=12)
axes[0].set_ylabel('Loss', fontsize=12)
axes[0].set_title('Loss ao longo do treinamento', fontsize=14, fontweight='bold')
axes[0].legend(fontsize=10)
axes[0].grid(True, alpha=0.3)

axes[1].plot(history['train_acc'], label='Train Acc', linewidth=2)
axes[1].plot(history['val_acc'], label='Val Acc', linewidth=2)
axes[1].set_xlabel('Epoch', fontsize=12)
axes[1].set_ylabel('Accuracy (%)', fontsize=12)
axes[1].set_title('Acurácia ao longo do treinamento', fontsize=14, fontweight='bold')
axes[1].legend(fontsize=10)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('../generated/training_history.png', dpi=300, bbox_inches='tight')
print("✅ Histórico de treinamento salvo: generated/training_history.png")

# Salvar metadados do modelo
test_acc = 100. * sum(np.array(all_preds) == np.array(all_labels)) / len(all_labels)
metadata = {
    'class_names': CLASS_NAMES,
    'img_size': IMG_SIZE,
    'best_val_acc': best_val_acc,
    'test_acc': test_acc,
    'num_classes': len(CLASSES),
    'model_type': 'ResNet50'
}

joblib.dump(metadata, '../generated/model_metadata.pkl')
print("✅ Metadados salvos: generated/model_metadata.pkl")

print("\n" + "=" * 70)
print("✅ TREINAMENTO CONCLUÍDO COM SUCESSO!")
print("=" * 70)
print(f"🎯 Melhor acurácia de validação: {best_val_acc:.2f}%")
print(f"🎯 Acurácia no teste: {test_acc:.2f}%")
print(f"💾 Modelo salvo: generated/breast_cancer_model_best.pth")
print(f"🚀 Pronto para deploy no Streamlit!")
print("=" * 70)
