# 🎓 EduMetrics: Sistem Prediksi Intervensi Akademik

EduMetrics adalah aplikasi berbasis web yang dirancang untuk membantu institusi pendidikan mendeteksi dini risiko penurunan performa akademik siswa. Dengan memanfaatkan algoritma **Machine Learning (Support Vector Machine)**, sistem ini memberikan analisis prediktif berdasarkan pola belajar dan kehadiran siswa.

---

## 🚀 Fitur Utama

### 1. **Analisis Performa Individu (Tab 1)**
- **Prediksi Real-Time**: Mengklasifikasikan status siswa menjadi "Aman" atau "Butuh Pendampingan".
- **Visualisasi Radar Chart**: Memetakan profil siswa secara multidimensi (Jam Belajar, Kehadiran, Skor) untuk melihat ketimpangan performa.
- **Speedometer Risk Gauge**: Menampilkan probabilitas risiko dalam bentuk indikator jarum jam yang intuitif.

### 2. **Evaluasi Kinerja Model (Tab 2)**
- **Feature Importance**: Transparansi mengenai variabel mana yang paling berpengaruh terhadap keputusan AI.

- **Confusion Matrix**: Visualisasi akurasi model untuk memvalidasi performa sistem terhadap data historis.
- **Explainable AI (XAI)**: Pendekatan yang memastikan setiap prediksi memiliki landasan teknis yang dapat dipertanggungjawabkan.

---

## 🛠️ Tech Stack

- **Bahasa Pemrograman**: [Python 3.9+](https://www.python.org/)
- **Framework Web**: [Streamlit](https://streamlit.io/)
- **Machine Learning**: [Scikit-Learn](https://scikit-learn.org/) (SVM Linear Kernel)
- **Visualisasi Data**: [Plotly](https://plotly.com/)
- **Data Manipulation**: [Pandas](https://pandas.pydata.org/) & [NumPy](https://numpy.org/)

---

## 📁 Struktur Direktori

```text
EduMetrics/
├── app.py              # File utama aplikasi Streamlit
├── models/
│   ├── svm_model.pkl   # Model SVM yang sudah dilatih
│   └── scaler.pkl      # Objek Standardizer untuk normalisasi data
├── data/
│   └── student_data.csv # Dataset historis (untuk evaluasi)
└── README.md           # Dokumentasi projek