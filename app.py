import streamlit as st
import pandas as pd
import pickle
import numpy as np
import plotly.graph_objects as go
import plotly.figure_factory as ff
from sklearn.metrics import confusion_matrix

# ==========================================
# 1. KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="EduMetrics - Analisis Performa",
    page_icon="📊",
    layout="wide"
)

# ==========================================
# 2. FUNGSI LOAD MODEL & SCALER
# ==========================================
@st.cache_resource
def load_assets():
    try:
        with open('models/svm_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('models/scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        return model, scaler
    except FileNotFoundError:
        st.error("⚠️ Model atau Scaler tidak ditemukan. Pastikan folder 'models' berisi file .pkl")
        return None, None

svm_model, scaler = load_assets()

# ==========================================
# 3. SIDEBAR (Input Data)
# ==========================================
st.sidebar.title("📊 Masukan Data Siswa")

# Slider dan Input (Disesuaikan dengan jangkauan jam belajar 0-15)
jam_belajar = st.sidebar.slider("Jam Belajar per Hari", 0.0, 15.0, 5.0, 0.5)
kehadiran = st.sidebar.slider("Persentase Kehadiran (%)", 0.0, 100.0, 80.0, 1.0)
skor_sebelumnya = st.sidebar.number_input("Skor Keseluruhan (Sebelumnya)", 0.0, 100.0, 70.0, 1.0)

analyze_btn = st.sidebar.button("Analisis Performa Siswa", use_container_width=True)

# ==========================================
# 4. KONTEN UTAMA & TABS
# ==========================================
st.title("🎓 EduMetrics: Sistem Klasifikasi Intervensi Akademik")
st.markdown("Menganalisis profil siswa menggunakan algoritma *Support Vector Machine*.")
st.divider()

# Mendefinisikan Tab
tab1, tab2 = st.tabs(["👤 Analisis Individu", "⚙️ Kinerja Model"])

# ------------------------------------------
# TAB 1: ANALISIS INDIVIDU
# ------------------------------------------
with tab1:
    if analyze_btn and svm_model is not None:
        # Preprocessing Input
        input_df = pd.DataFrame([[jam_belajar, kehadiran, skor_sebelumnya]], 
                                columns=['study_hours_per_day', 'attendance_percentage', 'overall_score'])
        
        # Scaling dan Prediksi
        input_scaled = scaler.transform(input_df)
        prediction = svm_model.predict(input_scaled)
        prob_risk = svm_model.predict_proba(input_scaled)[0][1] * 100
        
        # Tampilan Status Berdasarkan Prediksi
        if prediction[0] == 1:
            st.error("⚠️ **STATUS: BUTUH PENDAMPINGAN**")
            st.markdown("""
            **Analisis:** Sistem mendeteksi potensi penurunan performa. Fokuskan pendampingan pada area yang 
            menarik ke dalam (kempes) pada grafik Radar di bawah.
            """)
        else:
            st.success("✅ **STATUS: AMAN**")
            st.markdown("**Analisis:** Siswa menunjukkan pola belajar yang stabil. Pertahankan konsistensi ini.")

        st.divider()
        col1, col2 = st.columns(2, gap="large")

        # --- GRAFIK RADAR ---
        with col1:
            st.markdown("<h4 style='text-align: center;'>Jaring Profil Kebiasaan Siswa</h4>", unsafe_allow_html=True)
            categories = ['Jam Belajar', 'Skor Sebelumnya', 'Persentase Kehadiran']
            
            # Normalisasi jam belajar (max 15 jam = 100) untuk visualisasi jaring
            jam_scaled_vis = (jam_belajar / 15.0) * 100 
            
            fig_radar = go.Figure()
            # Batas Minimal Aman
            fig_radar.add_trace(go.Scatterpolar(
                r=[33, 65, 75], theta=categories, fill='none', name='Batas Minimal Aman',
                line_color='gray', line_dash='dash'
            ))
            # Profil Siswa
            fig_radar.add_trace(go.Scatterpolar(
                r=[jam_scaled_vis, skor_sebelumnya, kehadiran], theta=categories, fill='toself',
                name='Profil Siswa', line_color='#3b82f6', fillcolor='rgba(59, 130, 246, 0.2)'
            ))
            
            fig_radar.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                legend=dict(orientation="h", yanchor="bottom", y=1.1, xanchor="center", x=0.5),
                margin=dict(l=80, r=80, t=30, b=30), height=400
            )
            st.plotly_chart(fig_radar, use_container_width=True)

# --- GRAFIK GAUGE (SPEEDOMETER JARUM) ---
        with col2:
            st.markdown("<h4 style='text-align: center;'>Risiko Penurunan Performa (%)</h4>", unsafe_allow_html=True)
            
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number", 
                value=prob_risk,
                gauge={
                    'axis': {'range': [0, 100], 'tickwidth': 2},
                    
                    # 1. TRIK JARUM: Jadikan bar pengisi (progress bar) menjadi transparan
                    'bar': {'color': "rgba(0,0,0,0)", 'thickness': 0},
                    
                    'bgcolor': "white",
                    'borderwidth': 2,
                    'bordercolor': "gray",
                    'steps': [
                        {'range': [0, 40], 'color': "#86efac"},   # Hijau (Aman)
                        {'range': [40, 70], 'color': "#fde047"},  # Kuning (Waspada)
                        {'range': [70, 100], 'color': "#fca5a5"}  # Merah (Bahaya)
                    ],
                    
                    # 2. TRIK JARUM: Gunakan garis 'threshold' sebagai jarum penunjuk
                    'threshold': {
                        'line': {'color': "#1f2937", 'width': 7}, # Warna gelap dan tebal jarum
                        'thickness': 0.85, # Panjang jarum ditarik dari ujung luar ke dalam
                        'value': prob_risk
                    }
                }
            ))
            
            # Menambahkan titik (poros) di bagian tengah bawah agar semakin mirip jarum speedometer
            fig_gauge.update_layout(
                margin=dict(l=40, r=40, t=30, b=30), 
                height=400,
                annotations=[
                    dict(x=0.5, y=0.15, text="⚫", showarrow=False, font=dict(size=35, color="#1f2937"))
                ]
            )
            
            st.plotly_chart(fig_gauge, use_container_width=True)
    else:
        st.info("💡 Masukkan data di sidebar dan klik tombol **Analisis Performa Siswa** untuk melihat hasil.")

# ------------------------------------------
# TAB 2: KINERJA MODEL
# ------------------------------------------
with tab2:
    st.header("Evaluasi Kinerja Model SVM")
    st.divider()
    
    if svm_model is not None:
        col_fi, col_cm = st.columns(2, gap="large")
        
        # --- FEATURE IMPORTANCE ---
        with col_fi:
            st.subheader("1. Faktor Paling Berpengaruh")
            bobot = svm_model.coef_[0]
            fitur = ['Jam Belajar', 'Kehadiran (%)', 'Skor Sebelumnya']
            df_bobot = pd.DataFrame({'Fitur': fitur, 'Bobot': bobot}).sort_values(by='Bobot')
            
            fig_bar = go.Figure(go.Bar(
                x=df_bobot['Bobot'], y=df_bobot['Fitur'], orientation='h',
                marker_color=['#3b82f6' if v > 0 else '#ef4444' for v in df_bobot['Bobot']]
            ))
            fig_bar.update_layout(margin=dict(l=20, r=20, t=20, b=20), height=300)
            st.plotly_chart(fig_bar, use_container_width=True)
            st.info("💡 Batas biru (kanan) memperkuat status **Aman**, merah (kiri) memperkuat risiko.")

        # --- CONFUSION MATRIX ---
        with col_cm:
            st.subheader("2. Matriks Kebingungan")
            try:
                df_eval = pd.read_csv('data/student_performance_data.csv')
                # Logika target tetap sama dengan notebook
                df_eval['Target'] = df_eval.apply(lambda r: 1 if r['attendance_percentage'] < 75 or r['overall_score'] < 65 else 0, axis=1)
                
                X_eval_scaled = scaler.transform(df_eval[['study_hours_per_day', 'attendance_percentage', 'overall_score']])
                y_pred = svm_model.predict(X_eval_scaled)
                cm = confusion_matrix(df_eval['Target'], y_pred)
                
                fig_cm = ff.create_annotated_heatmap(
                    cm[::-1], x=['Prediksi: Aman', 'Prediksi: Bantuan'],
                    y=['Asli: Bantuan', 'Asli: Aman'], colorscale='Blues'
                )
                fig_cm.update_layout(margin=dict(l=20, r=20, t=40, b=20), height=300)
                st.plotly_chart(fig_cm, use_container_width=True)
            except:
                st.warning("⚠️ Data evaluasi tidak ditemukan.")