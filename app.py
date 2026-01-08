import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load model and scaler
model = joblib.load('crypto_vol_model.pkl')
scaler = joblib.load('scaler.pkl')

st.title("📈 Crypto Volatility Predictor")
st.write("Input current market features to forecast tomorrow's volatility.")

# Create input fields for user
col1, col2 = st.columns(2)
with col1:
    # Added min_value=0.0 to prevent negative inputs
    close = st.number_input("Current Close Price", min_value=0.0, value=20000.0)
    vol_7d = st.number_input("Current 7d Volatility", min_value=0.0, value=0.02)
    atr = st.number_input("ATR (Average True Range)", min_value=0.0, value=500.0)
with col2:
    # Added min_value=0.0 to prevent negative inputs
    volume = st.number_input("Trading Volume", min_value=0.0, value=1e9)
    liq_ratio = st.number_input("Liquidity Ratio (Vol/MCap)", min_value=0.0, value=0.05)
    log_ret = st.number_input("Today's Log Return", value=0.01) # Log return can be negative

# Predict button
if st.button("Predict Tomorrow's Volatility"):
    # Secondary validation check
    if close <= 0 or volume < 0:
        st.error("Error: Close Price and Volume must be non-negative values.")
    else:
        # Create feature array (placeholders for other features used during training)
        features = np.zeros((1, 13)) 
        
        # Mapping inputs to correct indices
        features[0, 3] = close
        features[0, 4] = volume
        features[0, 6] = log_ret
        features[0, 7] = vol_7d
        features[0, 11] = atr
        features[0, 12] = liq_ratio
        
        # Scale and Predict
        scaled_features = scaler.transform(features)
        prediction = model.predict(scaled_features)
        
        st.success(f"Forecasted Volatility: {prediction[0]:.4f}")
        st.info("Higher values indicate potential for significant price swings.")