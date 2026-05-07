import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

# 1. MEMUAT DATA
# Pastikan file CSV berada di folder yang sama dengan skrip Python ini
print("Memuat data...")
df = pd.read_excel('dataset.xlsx')

# 2. PENGOLAHAN DATA (PREPROCESSING)
print("Memproses data...")
# Mengubah teks pada 'Jenis Kelamin' menjadi angka (0 dan 1)
le_kelamin = LabelEncoder()
df['Jenis Kelamin'] = le_kelamin.fit_transform(df['Jenis Kelamin'])

# Mengubah teks pada 'Status Gizi' menjadi angka (0, 1, 2, 3)
le_status = LabelEncoder()
df['Status Gizi'] = le_status.fit_transform(df['Status Gizi'])

# Memisahkan Fitur (X) dan Target (y)
X = df[['Umur (bulan)', 'Jenis Kelamin', 'Tinggi Badan (cm)']]
y = df['Status Gizi']

# Membagi data menjadi Data Latih (80%) dan Data Uji (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. PEMODELAN XGBOOST
print("Melatih model XGBoost (ini mungkin memakan waktu beberapa detik/menit)...")
# objective 'multi:softprob' digunakan karena kelas target lebih dari dua
model = xgb.XGBClassifier(
    objective='multi:softprob', 
    num_class=4, 
    eval_metric='mlogloss',
    use_label_encoder=False
)

model.fit(X_train, y_train)

# 4. EVALUASI MODEL
print("Mengevaluasi hasil...")
# Meminta model menebak data uji
y_pred = model.predict(X_test)

# Menghitung akurasi
akurasi = accuracy_score(y_test, y_pred)
print(f"\nAkurasi Model: {akurasi * 100:.2f}%")

# Menampilkan laporan detail (Precision, Recall, F1-Score)
# Kita kembalikan angkanya ke nama aslinya agar mudah dibaca
target_names = le_status.classes_
print("\nLaporan Klasifikasi:")
print(classification_report(y_test, y_pred, target_names=target_names))