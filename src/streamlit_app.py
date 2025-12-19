
#Aplicação Web para Classificação de Histopatologia de Câncer de Mama
#Sistema de detecção de Carcinoma Ductal Invasivo (IDC) em imagens histopatológicas

import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import pandas as pd
import sqlite3
import joblib
import os
from datetime import datetime

st.set_page_config(
    page_title="BreastNet - Classificação de Histopatologia de Câncer de Mama",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #E91E63;
        text-align: center;
        padding: 1rem 0;
        font-weight: bold;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        padding-bottom: 2rem;
    }
    .prediction-box {
        background: linear-gradient(135deg, #E91E63 0%, #9C27B0 100%);
        color: white;
        padding: 2rem;
        border-radius: 10px;
        margin: 1rem 0;
        text-align: center;
    }
    .prediction-box-benign {
        background: linear-gradient(135deg, #4CAF50 0%, #8BC34A 100%);
        color: white;
        padding: 2rem;
        border-radius: 10px;
        margin: 1rem 0;
        text-align: center;
    }
    .warning-box {
        background-color: #fff3cd;
        border-left: 5px solid #ffc107;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 5px;
        color: #856404;
    }
    .info-box {
        background-color: #d1ecf1;
        border-left: 5px solid #17a2b8;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 5px;
        color: #0c5460;
    }
    .danger-box {
        background-color: #f8d7da;
        border-left: 5px solid #dc3545;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 5px;
        color: #721c24;
    }
    .success-box {
        background-color: #d4edda;
        border-left: 5px solid #28a745;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 5px;
        color: #155724;
    }
</style>
""", unsafe_allow_html=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
IMG_SIZE = 50

CLASS_DESCRIPTIONS = {
    'non_idc': {
        'name': 'Não-IDC (Tecido Normal/Benigno)',
        'description': 'Tecido mamário sem presença de Carcinoma Ductal Invasivo. Pode incluir tecido normal ou lesões benignas.',
        'risk': 'Baixo - Sem evidência de câncer invasivo',
        'recommendation': 'Continue com acompanhamento médico de rotina. Mantenha exames preventivos em dia.',
        'color': 'success'
    },
    'idc': {
        'name': 'IDC - Carcinoma Ductal Invasivo',
        'description': 'Presença detectada de Carcinoma Ductal Invasivo, o tipo mais comum de câncer de mama. Caracterizado por células cancerosas que se espalharam além dos ductos mamários.',
        'risk': 'ALTO - Câncer invasivo detectado',
        'recommendation': 'URGENTE: Procure imediatamente um oncologista especializado em câncer de mama. Tratamento precoce é fundamental.',
        'color': 'danger'
    }
}

def init_database():
    #Cria banco de dados SQLite para registro de predições
    db_path = '../generated/breast_cancer_logs.db'
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            predicted_class TEXT,
            confidence REAL,
            image_name TEXT,
            user_feedback TEXT
        )
    ''')
    
    conn.commit()
    conn.close()

def log_prediction(predicted_class, confidence, image_name, feedback=None):
    #Registra predição no banco de dados"""
    db_path = '../generated/breast_cancer_logs.db'
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    cursor.execute('''
        INSERT INTO predictions (predicted_class, confidence, image_name, user_feedback)
        VALUES (?, ?, ?, ?)
    ''', (predicted_class, confidence, image_name, feedback))
    
    conn.commit()
    conn.close()

def get_statistics():
    # Obtém estatísticas do banco de dados
    db_path = '../generated/breast_cancer_logs.db'
    if not os.path.exists(db_path):
        return pd.DataFrame()
    
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query("SELECT * FROM predictions", conn)
    conn.close()
    return df

@st.cache_resource
def load_model():
    # Carrega modelo treinado
    try:
        metadata_path = '../generated/model_metadata.pkl'
        model_path = '../generated/breast_cancer_model_best.pth'
        
        if not os.path.exists(metadata_path) or not os.path.exists(model_path):
            return None, None, None
        
        metadata = joblib.load(metadata_path)
        class_names = metadata['class_names']
        
        model = models.resnet50(pretrained=False)
        num_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, len(class_names))
        )
        
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        model = model.to(DEVICE)
        model.eval()
        
        return model, class_names, metadata
    except Exception as e:
        st.error(f"❌ Erro ao carregar modelo: {e}")
        return None, None, None

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def predict_image(image, model, class_names):
    #Realiza predição em uma imagem
    image_tensor = transform(image).unsqueeze(0).to(DEVICE)
    
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
    
    predicted_class = class_names[predicted.item()]
    confidence_value = confidence.item() * 100
    
    all_probs = probabilities[0].cpu().numpy()
    prob_dict = {class_names[i]: float(all_probs[i] * 100) for i in range(len(class_names))}
    
    return predicted_class, confidence_value, prob_dict

def main():
    init_database()
    
    st.markdown('<div class="main-header">🔬 BreastNet</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Sistema Inteligente de Classificação de Histopatologia de Câncer de Mama</div>', unsafe_allow_html=True)
    
    st.markdown("""
    <div class="warning-box">
        <strong>⚠️ AVISO MÉDICO IMPORTANTE:</strong><br>
        Este sistema é uma ferramenta de apoio diagnóstico e NÃO substitui a análise de um patologista qualificado.
        Sempre consulte profissionais médicos especializados para diagnóstico definitivo e tratamento adequado.
    </div>
    """, unsafe_allow_html=True)
    
    with st.sidebar:
        st.header("📋 Menu")
        page = st.radio("Navegação", ["🏠 Classificação", "📊 Estatísticas", "ℹ️ Sobre o Sistema"])
        
        st.markdown("---")
        st.markdown("### 🎯 Métricas do Modelo")
        
        model, class_names, metadata = load_model()
        
        if metadata:
            st.metric("Acurácia de Teste", f"{metadata['test_acc']:.2f}%")
            st.metric("Melhor Val. Acc", f"{metadata['best_val_acc']:.2f}%")
            st.metric("Tamanho da Imagem", f"{metadata['img_size']}x{metadata['img_size']}px")
        
        st.markdown("---")
        st.markdown("**Dataset:** Breast Histopathology")
        st.markdown("**Modelo:** ResNet50")
        st.markdown("**Transfer Learning:** ✅")
        st.markdown("**Classes:** IDC / Não-IDC")
    
    if page == "🏠 Classificação":
        if model is None:
            st.error("❌ Modelo não encontrado. Execute o script de treinamento primeiro.")
            st.code("cd src && python3.11 train_model.py", language="bash")
            return
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("📤 Upload da Imagem Histopatológica")
            
            st.markdown("""
            <div class="info-box">
                <strong>ℹ️ Formato esperado:</strong><br>
                • Imagens histopatológicas de tecido mamário<br>
                • Patches de 50x50 pixels (ou será redimensionado)<br>
                • Formatos: JPG, JPEG, PNG
            </div>
            """, unsafe_allow_html=True)
            
            uploaded_file = st.file_uploader(
                "Escolha uma imagem histopatológica",
                type=['jpg', 'jpeg', 'png'],
                help="Formatos aceitos: JPG, JPEG, PNG"
            )
            
            if uploaded_file is not None:
                image = Image.open(uploaded_file).convert('RGB')
                st.image(image, caption='Imagem Carregada', use_container_width=True)
                
                st.markdown(f"**Dimensões originais:** {image.size[0]} x {image.size[1]} pixels")
                
                if st.button("🔍 Analisar Imagem", type="primary", use_container_width=True):
                    with st.spinner("🧠 Analisando padrões histopatológicos..."):
                        predicted_class, confidence, prob_dict = predict_image(image, model, class_names)
                        
                        st.session_state['prediction'] = {
                            'class': predicted_class,
                            'confidence': confidence,
                            'probs': prob_dict,
                            'image_name': uploaded_file.name,
                            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        }
                        
                        log_prediction(predicted_class, confidence, uploaded_file.name)
        
        with col2:
            st.subheader("🎯 Resultado da Análise")
            
            if 'prediction' in st.session_state:
                pred = st.session_state['prediction']
                class_info = CLASS_DESCRIPTIONS[pred['class']]
                
                # Box de predição com cor baseada no resultado
                if class_info['color'] == 'success':
                    box_class = "prediction-box-benign"
                else:
                    box_class = "prediction-box"
                
                st.markdown(f"""
                <div class="{box_class}">
                    <h2>🔬 Diagnóstico Predito</h2>
                    <h1>{class_info['name']}</h1>
                    <h3>Confiança: {pred['confidence']:.2f}%</h3>
                </div>
                """, unsafe_allow_html=True)
                
                # Informações detalhadas
                st.markdown("### 📝 Informações do Diagnóstico")
                st.write(f"**Descrição:** {class_info['description']}")
                
                # Nível de risco
                risk_emoji = '🔴' if 'ALTO' in class_info['risk'] else '🟢'
                st.write(f"**Nível de Risco:** {risk_emoji} {class_info['risk']}")
                
                # Recomendação
                box_type = f"{class_info['color']}-box"
                st.markdown(f"""
                <div class="{box_type}">
                    <strong>💡 Recomendação Médica:</strong><br>
                    {class_info['recommendation']}
                </div>
                """, unsafe_allow_html=True)
                
                # Distribuição de probabilidades
                st.markdown("### 📊 Distribuição de Probabilidades")
                
                prob_df = pd.DataFrame({
                    'Classe': [CLASS_DESCRIPTIONS[k]['name'] for k in pred['probs'].keys()],
                    'Probabilidade (%)': list(pred['probs'].values())
                }).sort_values('Probabilidade (%)', ascending=False)
                
                st.dataframe(prob_df, use_container_width=True, hide_index=True)
                st.bar_chart(prob_df.set_index('Classe'))
                
                # Informações adicionais
                st.markdown("### 📅 Informações da Análise")
                st.write(f"**Arquivo:** {pred['image_name']}")
                st.write(f"**Data/Hora:** {pred['timestamp']}")
                
            else:
                st.info("👆 Faça upload de uma imagem histopatológica e clique em 'Analisar' para ver os resultados.")
                
                st.markdown("""
                <div class="info-box">
                    <strong>💡 Dica:</strong><br>
                    Para melhores resultados, utilize imagens histopatológicas de alta qualidade,
                    preferencialmente patches extraídos de slides digitalizados em alta resolução.
                </div>
                """, unsafe_allow_html=True)
    
    elif page == "📊 Estatísticas":
        st.subheader("📊 Estatísticas de Uso do Sistema")
        
        df_stats = get_statistics()
        
        if len(df_stats) > 0:
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Total de Análises", len(df_stats))
            
            with col2:
                idc_count = len(df_stats[df_stats['predicted_class'] == 'idc'])
                st.metric("Casos IDC Detectados", idc_count)
            
            with col3:
                avg_confidence = df_stats['confidence'].mean()
                st.metric("Confiança Média", f"{avg_confidence:.2f}%")
            
            st.markdown("---")
            
            # Distribuição de predições
            st.markdown("### 📈 Distribuição de Predições")
            pred_counts = df_stats['predicted_class'].value_counts()
            
            chart_data = pd.DataFrame({
                'Classe': [CLASS_DESCRIPTIONS[k]['name'] for k in pred_counts.index],
                'Quantidade': pred_counts.values
            })
            
            st.bar_chart(chart_data.set_index('Classe'))
            
            # Histórico recente
            st.markdown("### 📋 Histórico Recente (Últimas 10 análises)")
            recent = df_stats.sort_values('timestamp', ascending=False).head(10)
            recent_display = recent[['timestamp', 'predicted_class', 'confidence', 'image_name']].copy()
            recent_display['predicted_class'] = recent_display['predicted_class'].map(
                lambda x: CLASS_DESCRIPTIONS[x]['name']
            )
            recent_display.columns = ['Data/Hora', 'Classe Predita', 'Confiança (%)', 'Arquivo']
            st.dataframe(recent_display, use_container_width=True, hide_index=True)
            
        else:
            st.info("📭 Nenhuma análise realizada ainda. Comece fazendo upload de uma imagem!")
    
    elif page == "ℹ️ Sobre o Sistema":
        st.subheader("ℹ️ Sobre o BreastNet")
        
        st.markdown("""
        ### 🎯 Objetivo
        
        O **BreastNet** é um sistema de inteligência artificial desenvolvido para auxiliar na detecção de 
        **Carcinoma Ductal Invasivo (IDC)** em imagens histopatológicas de tecido mamário.
        
        ### 🔬 O que é IDC?
        
        O **Carcinoma Ductal Invasivo (IDC)** é o tipo mais comum de câncer de mama, representando cerca de 
        80% de todos os casos. Ele se origina nos ductos mamários e tem a capacidade de se espalhar para 
        outros tecidos.
        
        ### 🤖 Tecnologia
        
        - **Modelo:** ResNet50 com Transfer Learning
        - **Dataset:** Breast Histopathology Images
        - **Classes:** 2 (IDC e Não-IDC)
        - **Tamanho das imagens:** 50x50 pixels
        - **Framework:** PyTorch
        
        ### 📊 Desempenho
        """)
        
        if metadata:
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Acurácia de Teste", f"{metadata['test_acc']:.2f}%")
            with col2:
                st.metric("Acurácia de Validação", f"{metadata['best_val_acc']:.2f}%")
        
        st.markdown("""
        ### ⚠️ Limitações
        
        - Este sistema é uma ferramenta de **apoio diagnóstico** e não substitui a análise de um patologista
        - A decisão final sobre diagnóstico e tratamento deve ser feita por profissionais médicos qualificados
        - O modelo foi treinado em um dataset específico e pode não generalizar perfeitamente para todos os casos
        
        ### 📚 Referências
        
        - Dataset: [Breast Histopathology Images - Kaggle](https://www.kaggle.com/datasets/paultimothymooney/breast-histopathology-images)
        - Artigo: Cruz-Roa et al. (2014) - Automatic detection of invasive ductal carcinoma in whole slide images
        
        ### 👨‍💻 Desenvolvimento
        
        Sistema desenvolvido com PyTorch, Streamlit e ResNet50 para fins educacionais e de pesquisa.
        """)

if __name__ == "__main__":
    main()
