import streamlit as st
import pandas as pd
from tensorflow.keras.models import load_model
import pickle


st.title("Passenger Survival Chances - Titanic Version")
pclass = st.slider('Enter The Passenger Class :',1,3)
sex = st.selectbox('Enter The Passenger Gender :',['male','female'])
sibsp = st.slider('Enter The Passenger Sibling/Spouse :',0,8)
parch = st.slider('Enter The Passenger Parent/Children :',0,6)
fare = st.number_input('Enter the Passenger Fare :')
embarked = st.selectbox('Enter The Passenger Onboarding Station', ['Cherbourg','Queenstown','Southampton'])

data = pd.DataFrame([{'pclass':pclass,'sex':sex,'sibsp':sibsp,'parch':parch,'fare':fare,'embark':embarked}])




with open('label_encode.pkl','rb') as file:
    le = pickle.load(file)

with open('one_hot_encode.pkl','rb') as file:
    ohe = pickle.load(file)

with open('standard_scale.pkl','rb') as file:
    ss = pickle.load(file)

model = load_model('model.h5')


data['sex'] = le.transform(data['sex'])

embark = ohe.transform([data['embark']])

embark = pd.DataFrame(embark,columns=ohe.get_feature_names_out())

data = pd.concat([data.drop(columns=['embark']),embark],axis=1)

data[['pclass','sibsp','parch','fare']] = ss.transform(data[['pclass','sibsp','parch','fare']])

y = model.predict(data)

y = y[0][0]

y = y*100

def chance(number):
    if number >= 50:
        return "Passenger Might Survive! :) "
    else:
        return "Passenger Might Not Survive :("

if st.button('Submit'):
    st.write(f"The Probability of Passenger Survival is : {y:.2f} %" )
    st.write(chance(y))
    