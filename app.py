import streamlit as st
import librosa, numpy as np, joblib

# نجيبو الـ Model اللي دربنا
model = joblib.load("best_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("Voice Game - قول Left ولا Right")

# بلاصة الـ Player
if "x" not in st.session_state:
    st.session_state.x = 200
if "y" not in st.session_state:
    st.session_state.y = 200

# اللاعب كيسجل صوتو
audio = st.audio_input("سجل صوتك: قول Left, Right, Up, Down, Go")

if audio:
    # نحفظو الصوت
    with open("temp.wav", "wb") as f:
        f.write(audio.getbuffer())
    
    # نحولوه لـ MFCC بحال فـ Colab
    y, sr = librosa.load("temp.wav", sr=16000)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    feat = np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])
    feat = scaler.transform([feat])
    word = model.predict(feat)[0]
    
    st.success(f"الـ Model سمع: {word}")

    # نحركو الـ Player
    if word == "left":
        st.session_state.x -= 40
    elif word == "right":
        st.session_state.x += 40
    elif word == "up":
        st.session_state.y -= 40
    elif word == "down":
        st.session_state.y += 40
    elif word == "go":
        st.session_state.y -= 80

# نرسمو الـ Game
st.markdown(f"""
<div style="width:400px; height:400px; border:2px solid black; position:relative; background:#f0f0f0;">
  <div style="width:40px; height:40px; background:red; border-radius:50%; position:absolute; left:{st.session_state.x}px; top:{st.session_state.y}px;"></div>
</div>
""", unsafe_allow_html=True)