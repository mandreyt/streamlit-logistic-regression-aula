import streamlit as st
import pickle
import pandas as pd
import numpy as np

# Carregar o modelo e o scaler
with open('modelo/logistic_model.pkl', 'rb') as model_file:
    logistic_model, scaler = pickle.load(model_file)

# Título da aplicação
st.title("Predição de Compra")

# Entrada de dados do usuário
st.header("Informações do Usuário")
gender = st.selectbox("Gênero", ["Masculino", "Feminino"])
age = st.number_input("Idade", min_value=18, max_value=100, value=25)
estimated_salary = st.number_input("Salário Estimado", min_value=15000, max_value=150000, value=50000)

# Converter entrada de dados
gender_encoded = 1 if gender == "Masculino" else 0
input_data = np.array([[gender_encoded, age, estimated_salary]])
input_data[:, 1:] = scaler.transform(input_data[:, 1:])

# Prever compra
if st.button("Prever"):
    prediction = logistic_model.predict(input_data)
    probability = logistic_model.predict_proba(input_data)[0, 1]

    if prediction[0] == 1:
        st.success(f"Usuário provavelmente fará uma compra! (Probabilidade: {probability:.2f})")
    else:
        st.error(f"Usuário provavelmente não fará uma compra. (Probabilidade: {probability:.2f})")