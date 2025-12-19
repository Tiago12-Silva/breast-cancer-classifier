
#Script para inicializar o banco de dados SQLite
#Cria a estrutura de tabelas e insere alguns dados de exemplo

import sqlite3
import os
from datetime import datetime, timedelta
import random

# Criar diretório se não existir
os.makedirs('../generated', exist_ok=True)

db_path = '../generated/breast_cancer_logs.db'

print("=" * 70)
print("INICIALIZAÇÃO DO BANCO DE DADOS")
print("=" * 70)

# Conectar ao banco de dados (cria se não existir)
conn = sqlite3.connect(db_path)
cursor = conn.cursor()

# Criar tabela de predições
cursor.execute('''
    CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
        predicted_class TEXT NOT NULL,
        confidence REAL NOT NULL,
        image_name TEXT NOT NULL,
        user_feedback TEXT
    )
''')

print("\n✅ Tabela 'predictions' criada com sucesso!")

# Verificar se já existem dados
cursor.execute("SELECT COUNT(*) FROM predictions")
count = cursor.fetchone()[0]

if count == 0:
    print("\n📊 Inserindo dados de exemplo...")
    
    # Dados de exemplo
    sample_data = [
        ('non_idc', 98.5, 'sample_image_001.png', None),
        ('idc', 95.2, 'sample_image_002.png', None),
        ('non_idc', 99.1, 'sample_image_003.png', None),
        ('non_idc', 97.8, 'sample_image_004.png', None),
        ('idc', 92.3, 'sample_image_005.png', None),
        ('non_idc', 99.5, 'sample_image_006.png', None),
        ('idc', 88.7, 'sample_image_007.png', None),
        ('non_idc', 96.4, 'sample_image_008.png', None),
        ('non_idc', 98.9, 'sample_image_009.png', None),
        ('idc', 94.1, 'sample_image_010.png', None),
    ]
    
    # Inserir com timestamps variados (últimos 7 dias)
    for i, (pred_class, confidence, img_name, feedback) in enumerate(sample_data):
        # Gerar timestamp aleatório nos últimos 7 dias
        days_ago = random.randint(0, 7)
        hours_ago = random.randint(0, 23)
        timestamp = datetime.now() - timedelta(days=days_ago, hours=hours_ago)
        
        cursor.execute('''
            INSERT INTO predictions (timestamp, predicted_class, confidence, image_name, user_feedback)
            VALUES (?, ?, ?, ?, ?)
        ''', (timestamp.strftime("%Y-%m-%d %H:%M:%S"), pred_class, confidence, img_name, feedback))
    
    conn.commit()
    print(f"✅ {len(sample_data)} registros de exemplo inseridos!")

else:
    print(f"\n✅ Banco de dados já contém {count} registros.")

# Mostrar estatísticas
cursor.execute("SELECT predicted_class, COUNT(*) as count FROM predictions GROUP BY predicted_class")
stats = cursor.fetchall()

print("\n📊 Estatísticas do banco de dados:")
print("-" * 70)
for class_name, count in stats:
    class_display = "IDC" if class_name == "idc" else "Não-IDC"
    print(f"   {class_display}: {count} predições")

cursor.execute("SELECT AVG(confidence) FROM predictions")
avg_confidence = cursor.fetchone()[0]
if avg_confidence:
    print(f"   Confiança média: {avg_confidence:.2f}%")

cursor.execute("SELECT COUNT(*) FROM predictions")
total = cursor.fetchone()[0]
print(f"   Total de predições: {total}")

# Mostrar últimas 5 predições
print("\n📋 Últimas 5 predições:")
print("-" * 70)
cursor.execute("""
    SELECT timestamp, predicted_class, confidence, image_name 
    FROM predictions 
    ORDER BY timestamp DESC 
    LIMIT 5
""")

for row in cursor.fetchall():
    timestamp, pred_class, confidence, img_name = row
    class_display = "IDC" if pred_class == "idc" else "Não-IDC"
    print(f"   {timestamp} | {class_display:10s} | {confidence:5.1f}% | {img_name}")

conn.close()

print("\n" + "=" * 70)
print("✅ BANCO DE DADOS INICIALIZADO COM SUCESSO!")
print("=" * 70)
print(f"\n📁 Localização: {os.path.abspath(db_path)}")
print("💡 O banco será atualizado automaticamente quando você usar a aplicação web.")
print("=" * 70)
