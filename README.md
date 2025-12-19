# breast-cancer-classifer

Projeto breast cancer — um sistema de classificação automática de câncer de mama em imagens histopatológicas utilizando técnicas de Deep Learning e o dataset Breast Histopathology Images (IDC).
O objetivo do projeto é replicar metodologias descritas em artigos científicos, treinar modelos e desenvolver uma aplicação web em Streamlit capaz de classificar imagens de tecido mamário e registrar as interações em um banco de dados.

## Integrantes do Grupo
- Tiago Silva 
- Eliel Everton
- Victor jehan 

## Conteúdo do Projeto
- Scripts de pré-processamento e treinamento  
- Experimentos baseados em artigos científicos  
- Aplicação Web com Streamlit  
- Banco de dados SQLite/MySQL para registro das interações  
- Artigo científico em desenvolvimento  

## Dataset
-[Breast Cancer: Breast Histopathology Images (IDC) — a large collection of histopathological images of breast tissue](https://www.kaggle.com/datasets/paultimothymooney/breast-histopathology-images/data)

## Objetivo
Desenvolver um modelo de deep learning capaz de classificar imagens histopatológicas de câncer de mama, distinguindo tecidos IDC positivos e negativos, e disponibilizar essa solução em uma aplicação acessível para fins educacionais e de pesquisa.

## Status
- Experimentação inicial em andame nto  
- Artigo em escrita  
- Aplicação em desenvolvimento

## Como rodar
- **OBS:** Mais jeitos de rodar os códigos em [run](run.py), e antes de instalar o dataset, leia [dataset_install](src/dataset_install.py)
```bash
# Instale as dependências
pip install -r requirements.txt

# Para instalar o dataset
python run.py install

# Para treinar
python run.py train

# Para iniciar o streamlit (CLI)
streamlit run ./src/streamlit_app.py
```
