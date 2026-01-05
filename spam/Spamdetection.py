from asyncore import read
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer# text to numerical data
from sklearn.naive_bayes import MultinomialNB#classify data
import streamlit as st
data=pd.read_csv("spam.csv")


data.drop_duplicates(inplace=True)
data.isnull().sum()

data['Category']=data['Category'].replace(['ham','spam'],['Not Spam','Spam'])

X=data['Message']
y=data['Category']

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42, shuffle=True)

cv=CountVectorizer(stop_words='english')#i am are ignore cz that doesnot decide spam
x=cv.fit_transform(X_train)

model=MultinomialNB()
model.fit(x,y_train)

x1=cv.transform(X_test)
# print(model.score(x1,y_test))

def predict(message):
    input_message=cv.transform([message]).toarray()
    result=model.predict(input_message)
    return result

st.header('Spam Detation')

input_mess=st.text_input('Enter message Here')
if st.button('Validate'):
    output=predict(input_mess)
    st.success(f"Prediction: {output[0]}")
