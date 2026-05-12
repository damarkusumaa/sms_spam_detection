import pickle
import streamlit as st

try:
    tf_idf = pickle.load(open('tfidf_vectorizer.sav', 'rb'))
    model = pickle.load(open('random_forest_model.sav', 'rb'))
except FileNotFoundError:
    st.error("File model atau vectorizer tidak ditemukan. Pastikan sudah menjalankan proses training.")

st.set_page_config(page_title="SMS Spam Detector", page_icon="📩")
st.title("📩 SMS Spam Classification")
st.write("Aplikasi ini mendeteksi apakah sebuah pesan termasuk **Spam** atau **Ham** (Pesan Normal).")

message = st.text_area("Masukkan pesan SMS di sini:", placeholder="Contoh: WINNER! You have won a prize...")

if st.button("Check Message"):
    if message.strip():
        try:
            text_tfidf = tf_idf.transform([message])
            
            # Melakukan prediksi
            prediction = model.predict(text_tfidf)
            
            st.subheader("Hasil Analisis:")
            if prediction[0].lower() == 'spam':
                st.error("**SPAM**: Hati-hati, pesan ini terindikasi sebagai pesan mengganggu atau penipuan.")
            else:
                st.success("**HAM**: Pesan ini aman dan terlihat normal.")
                
        except Exception as e:
            st.error(f"Terjadi kesalahan saat pemrosesan: {e}")
    else:
        st.warning("Silakan masukkan teks pesan terlebih dahulu.")

st.markdown("---")
st.caption("Model ini menggunakan Random Forest Classifier & TF-IDF Vectorizer.")