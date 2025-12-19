import os
import sys
import subprocess

def print_banner():
    print("=" * 70)
    print("🔬 BreastNet - Classificador de Histopatologia de Câncer de Mama")
    print("=" * 70)
    print()

def check_model_exists():
    """Verifica se o modelo treinado existe"""
    model_path = "generated/breast_cancer_model_best.pth"
    metadata_path = "generated/model_metadata.pkl"
    
    return os.path.exists(model_path) and os.path.exists(metadata_path)

def check_dataset_exists():
    """Verifica se o dataset existe"""
    dataset_path = "dataset"
    if not os.path.exists(dataset_path):
        return False
    
    # Verificar se há pastas de pacientes
    subdirs = [d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))]
    return len(subdirs) > 0

def main():
    print_banner()
    
    print("📋 Menu Principal:\n")
    print("1. 🌐 Executar Aplicação Web (Streamlit)")
    print("2. 🎓 Treinar Modelo")
    print("3. 📊 Gerar Dataset Sintético de Demonstração")
    print("4. 📥 Instruções para Download do Dataset Real")
    print("5. ❌ Sair")
    print()
    
    choice = input("Escolha uma opção (1-5): ").strip()
    
    if choice == "1":
        print("\n🌐 Iniciando aplicação web...")
        
        if not check_model_exists():
            print("\n⚠️  AVISO: Modelo não encontrado!")
            print("   Execute a opção 2 para treinar o modelo primeiro.")
            print("   Ou execute a opção 3 para gerar um dataset de demonstração.")
            return
        
        print("\n✅ Modelo encontrado!")
        print("🚀 Iniciando Streamlit...\n")
        
        os.chdir("src")
        # Linha 58 do arquivo corrigido
        subprocess.run(["python", "-m", "streamlit", "run", "streamlit_app.py"])

    
    elif choice == "2":
        print("\n🎓 Iniciando treinamento do modelo...")
        
        if not check_dataset_exists():
            print("\n⚠️  AVISO: Dataset não encontrado!")
            print("\nOpções:")
            print("   A) Execute a opção 3 para gerar dataset sintético de demonstração")
            print("   B) Execute a opção 4 para instruções de download do dataset real")
            return
        
        print("\n✅ Dataset encontrado!")
        print("🚀 Iniciando treinamento...\n")
        
        os.chdir("src")
        # Linha 74 do arquivo corrigido
        subprocess.run(["python", "train_model.py"])

    
    elif choice == "3":
        print("\n📊 Gerando dataset sintético de demonstração...")
        print("\n⚠️  NOTA: Este é um dataset sintético para DEMONSTRAÇÃO.")
        print("   Para uso real, baixe o dataset completo do Kaggle.\n")
        
        confirm = input("Deseja continuar? (s/n): ").strip().lower()
        if confirm == 's':
            os.chdir("src")
            subprocess.run(["python", "generate_sample_dataset.py"])
        else:
            print("Operação cancelada.")
    
    elif choice == "4":
        print("\n📥 INSTRUÇÕES PARA DOWNLOAD DO DATASET REAL\n")
        print("=" * 70)
        print("\n1. Acesse: https://www.kaggle.com/datasets/paultimothymooney/breast-histopathology-images")
        print("2. Faça login na sua conta Kaggle")
        print("3. Clique no botão 'Download' (1.6 GB)")
        print("4. Extraia o arquivo ZIP baixado")
        print("5. Coloque o conteúdo extraído na pasta: dataset/")
        print("\n" + "=" * 70)
        print("\nAlternativamente, usando a API do Kaggle:")
        print("\n1. Instale: pip install kaggle")
        print("2. Configure credenciais em ~/.kaggle/kaggle.json")
        print("3. Execute: kaggle datasets download -d paultimothymooney/breast-histopathology-images")
        print("4. Extraia o arquivo na pasta dataset/")
        print("\n" + "=" * 70)
    
    elif choice == "5":
        print("\n👋 Encerrando... Até logo!")
        sys.exit(0)
    
    else:
        print("\n❌ Opção inválida! Escolha entre 1 e 5.")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 Operação cancelada pelo usuário. Até logo!")
        sys.exit(0)
