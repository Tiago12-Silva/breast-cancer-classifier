
#Script para visualizar o conteúdo do banco de dados

import sqlite3
import os

db_path = '../generated/breast_cancer_logs.db'

if not os.path.exists(db_path):
    print("❌ Banco de dados não encontrado!")
    print(f"   Esperado em: {os.path.abspath(db_path)}")
    print("\n💡 Execute primeiro: python3.11 init_database.py")
    exit(1)

print("=" * 70)
print("VISUALIZAÇÃO DO BANCO DE DADOS")
print("=" * 70)

conn = sqlite3.connect(db_path)
cursor = conn.cursor()

# Estatísticas gerais
cursor.execute("SELECT COUNT(*) FROM predictions")
total = cursor.fetchone()[0]

cursor.execute("SELECT COUNT(*) FROM predictions WHERE predicted_class = 'idc'")
idc_count = cursor.fetchone()[0]

cursor.execute("SELECT COUNT(*) FROM predictions WHERE predicted_class = 'non_idc'")
non_idc_count = cursor.fetchone()[0]

cursor.execute("SELECT AVG(confidence) FROM predictions")
avg_confidence = cursor.fetchone()[0]

print(f"\n📊 ESTATÍSTICAS GERAIS")
print("-" * 70)
print(f"   Total de predições: {total}")
print(f"   Casos IDC: {idc_count} ({idc_count/total*100:.1f}%)")
print(f"   Casos Não-IDC: {non_idc_count} ({non_idc_count/total*100:.1f}%)")
print(f"   Confiança média: {avg_confidence:.2f}%")

# Todas as predições
print(f"\n📋 TODAS AS PREDIÇÕES ({total} registros)")
print("-" * 70)
print(f"{'ID':<5} {'Data/Hora':<20} {'Classe':<12} {'Conf.':<8} {'Imagem':<30}")
print("-" * 70)

cursor.execute("""
    SELECT id, timestamp, predicted_class, confidence, image_name 
    FROM predictions 
    ORDER BY timestamp DESC
""")

for row in cursor.fetchall():
    id_val, timestamp, pred_class, confidence, img_name = row
    class_display = "IDC" if pred_class == "idc" else "Não-IDC"
    print(f"{id_val:<5} {timestamp:<20} {class_display:<12} {confidence:>5.1f}%  {img_name:<30}")

# Distribuição por dia
print(f"\n📅 DISTRIBUIÇÃO POR DIA")
print("-" * 70)
cursor.execute("""
    SELECT DATE(timestamp) as date, COUNT(*) as count 
    FROM predictions 
    GROUP BY DATE(timestamp)
    ORDER BY date DESC
""")

for row in cursor.fetchall():
    date, count = row
    print(f"   {date}: {count} predições")

conn.close()

print("\n" + "=" * 70)
print("✅ Visualização concluída!")
print("=" * 70)
