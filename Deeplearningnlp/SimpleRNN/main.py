import streamlit as st
import numpy as np
import tensorflow as tf
import pandas as pd
import pickle
import os
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import load_model

word_index = imdb.get_word_index()
##word_index

reverse_word_index = {value: key for key, value in word_index.items()}
current_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(current_dir, 'simple_RNN_imdb.h5')

model = load_model(model_path)
## model = load_model('simple_RNN_imdb.h5')

## step 2 helper function
def decode_review(encoded_reiew):
    return ' '.join([reverse_word_index.get(i-3,'?') for i in sample_review])

def preprocess_text(text):
    words = text.lower().split()
    encoded_review = [word_index.get(word,2) + 3 for word in words]
    padded_review = sequence.pad_sequences([encoded_review],maxlen=500)
    return padded_review

## step 3
## PREDICTION FUNCTION
def predict_sentiment(review):
    preprocessed_input = preprocess_text(review)

    Prediction = model.predict(preprocessed_input)

    sentiment = 'Positive' if Prediction[0][0] > 0.5 else 'Negative'

    return sentiment, Prediction[0][0]

## streamlit app
st.title('IMDB Movie review Sentiment Analysis')
st.write('Enter a movie review to classify it as positive or negative.')

#User input
user_input = st.text_area('Movie Review')

if st.button('Classify'):
    preprocessed_input =preprocess_text(user_input)

    #make prediction
    prediction = model.predict(preprocessed_input)
    sentiment = 'Positive' if prediction[0][0] > 0.5 else 'Negative'

    #display the result
    st.write(f'Sentiment: {sentiment}')
    st.write(f'Prediction Score: {prediction[0][0]}')
else:
    st.write('Please enter a movie review.')
