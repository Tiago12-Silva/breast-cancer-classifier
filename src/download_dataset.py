import os
import sys

print("=" * 70)
print("DOWNLOAD DO DATASET - Breast Histopathology Images")
print("=" * 70)
print("\n⚠️  INSTRUÇÕES PARA DOWNLOAD MANUAL:\n")
print("1. Acesse: https://www.kaggle.com/datasets/paultimothymooney/breast-histopathology-images")
print("2. Faça login na sua conta Kaggle")
print("3. Clique no botão 'Download' (1.6 GB)")
print("4. Extraia o arquivo ZIP baixado")
print("5. Coloque o conteúdo extraído na pasta: dataset/")
print("\n" + "=" * 70)
print("\nAlternativamente, você pode usar a API do Kaggle:")
print("\n1. Instale: pip install kaggle")
print("2. Configure suas credenciais em ~/.kaggle/kaggle.json")
print("3. Execute: kaggle datasets download -d paultimothymooney/breast-histopathology-images")
print("4. Extraia o arquivo na pasta dataset/")
print("\n" + "=" * 70)

# Verificar se o dataset já existe
dataset_path = "../dataset"
if os.path.exists(dataset_path):
    subdirs = [d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))]
    if len(subdirs) > 0:
        print(f"\n✅ Dataset encontrado! {len(subdirs)} pastas de pacientes detectadas.")
        sys.exit(0)
    else:
        print("\n❌ Pasta dataset/ existe mas está vazia.")
        sys.exit(1)
else:
    print("\n❌ Pasta dataset/ não encontrada.")
    sys.exit(1)
