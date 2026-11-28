import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import r2_score, mean_squared_error

@st.cache_resource
def load_artifacts():
    with open('model.pkl', 'rb') as f:
        artifacts = pickle.load(f)
    return artifacts['model'], artifacts['scaler'], artifacts['columns']

@st.cache_data
def load_data():
    df = pd.read_csv('df_train.csv')
    return df

model, scaler, expected_columns = load_artifacts()
df_train = load_data()

st.set_page_config(page_title='Предсказание автомобиля', layout='wide')
st.title('Предсказание стоимости подержанного автомобиля')

st.header('1. Разведочный анализ данных (EDA)')
st.write('Исследуем распределения числовых признаков и зависимость цены от категориальных.')

st.subheader('Матрица корреляций по Спирмену')
numeric_cols = df_train.select_dtypes(include=['int64', 'float64']).columns
corr_matrix = df_train[numeric_cols].corr(method='spearman')
fig_corr, ax_corr = plt.subplots(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', ax=ax_corr, cbar_kws={'shrink': .8})
plt.xticks(rotation=45, ha='right')
plt.title('Корреляционная матрица по Спирмену')
st.pyplot(fig_corr)
plt.clf()

st.subheader('Распределение числовых признаков')
fig_box, ax_box = plt.subplots(figsize=(12, 10))
df_train.select_dtypes(include=['int64', 'float64']).plot(kind='box', subplots=True, layout=(3, 3), figsize=(12, 10), ax=ax_box)
plt.tight_layout()
st.pyplot(plt.gcf())
plt.clf()

st.subheader('Средняя цена по категориальным признакам')
cat_cols = df_train.drop('name', axis=1, errors='ignore').select_dtypes(include=['object']).columns
cat_cols_to_plot = [col for col in cat_cols if col in ['fuel', 'seller_type', 'transmission', 'owner']]

if cat_cols_to_plot:
    fig_bar, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.flatten()
    for i, col in enumerate(cat_cols_to_plot):
        sns.barplot(data=df_train, x=col, y='selling_price', hue=col, legend=False, ax=axes[i], palette='Set2')
        axes[i].set_title(f'Средняя цена по: {col}')
        axes[i].set_xlabel('')
        axes[i].set_ylabel('Средняя цена')
        axes[i].tick_params(axis='x', rotation=45)
    plt.tight_layout()
    st.pyplot(fig_bar)
    plt.clf()

st.header('2. Важность признаков')

if hasattr(model, 'best_estimator_'):
    coef = model.best_estimator_.coef_
elif hasattr(model, 'steps'):
    coef = model.steps[-1][1].coef_
elif hasattr(model, 'coef_'):
    coef = model.coef_
else:
    coef = None

if coef is not None:
    weights = pd.DataFrame({'Feature': expected_columns, 'Weight': coef})
    weights['AbsWeight'] = weights['Weight'].abs()
    weights = weights.sort_values(by='AbsWeight', ascending=False).head(15)
    
    fig_w, ax_w = plt.subplots(figsize=(10, 6))
    sns.barplot(x='Weight', y='Feature', data=weights, ax=ax_w, palette='coolwarm')
    plt.title('Топ-15 самых важных признаков')
    st.pyplot(fig_w)
else:
    st.info('Не удалось извлечь веса из модели.')

st.header('3. Работа с моделью')

tab1, tab2 = st.tabs(['Загрузить CSV и посчитать метрики', 'Ручной ввод одного авто'])

with tab1:
    uploaded_file = st.file_uploader('Выберите CSV-файл', type='csv')
    
    if uploaded_file is not None:
        user_df = pd.read_csv(uploaded_file)
        st.write('Предпросмотр данных:')
        st.dataframe(user_df.head())
        
        if 'selling_price' in user_df.columns:
            X_user = user_df.drop(columns=['selling_price'])
            y_true = user_df['selling_price']
            
            X_user['year_sq'] = X_user['year'] ** 2
            X_user['power_per_engine'] = X_user['max_power'] / X_user['engine']
            X_user['name'] = X_user['name'].apply(lambda x: str(x).split()[0])
            
            cat_cols_user = ['name', 'fuel', 'seller_type', 'transmission', 'owner', 'seats']
            X_user_ohe = pd.get_dummies(X_user, columns=cat_cols_user, drop_first=True)
            X_user_final = X_user_ohe.reindex(columns=expected_columns, fill_value=0)
            
            try:
                X_user_scaled = scaler.transform(X_user_final)
                y_pred = model.predict(X_user_scaled)
                
                r2 = r2_score(y_true, y_pred)
                mse = mean_squared_error(y_true, y_pred)
                
                st.success('Данные успешно обработаны!')
                col_m1, col_m2 = st.columns(2)
                col_m1.metric('R²', f'{r2:.3f}')
                col_m2.metric('MSE', f'{mse:,.0f}')
                
                results_df = pd.DataFrame({'Реальная цена': y_true, 'Предсказанная цена': y_pred})
                st.dataframe(results_df.head())
                
            except Exception as e:
                st.error(f'Ошибка при обработке файла: {e}')
        else:
            st.warning('В файле нет колонки "selling_price". Метрики посчитать не удастся.')

with tab2:
    with st.form('input_form'):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            year = st.number_input('Год выпуска', min_value=1990, max_value=2024, value=2015)
            km_driven = st.number_input('Пробег (км)', min_value=0, value=50000)
            name = st.text_input('Название (Бренд и модель)', 'Maruti Swift')
            
        with col2:
            engine = st.number_input('Объем двигателя', min_value=600, max_value=4000, value=1200)
            max_power = st.number_input('Мощность (л.с.)', min_value=30.0, max_value=400.0, value=80.0)
            mileage = st.number_input('Пробег на литр (mileage)', min_value=0.0, max_value=50.0, value=20.0)
            
        with col3:
            seats = st.selectbox('Количество мест', [4, 5, 6, 7, 8])
            fuel = st.selectbox('Тип топлива', ['Petrol', 'Diesel', 'LPG', 'CNG'])
            seller_type = st.selectbox('Тип продавца', ['Individual', 'Dealer', 'Trustmark Dealer'])
            transmission = st.selectbox('Коробка передач', ['Manual', 'Automatic'])
            owner = st.selectbox('Владелец', ['First Owner', 'Second Owner', 'Third Owner', 'Fourth & Above Owner'])
            torque = st.number_input('Крутящий момент (torque)', min_value=0.0, value=150.0)
            max_torque_rpm = st.number_input('Макс. обороты (max_torque_rpm)', min_value=0.0, value=2000.0)

        submitted = st.form_submit_button('Рассчитать цену')
        
        if submitted:
            input_df = pd.DataFrame([{
                'year': year, 'km_driven': km_driven, 'engine': engine,
                'max_power': max_power, 'mileage': mileage, 'seats': seats,
                'name': name, 'fuel': fuel, 'seller_type': seller_type,
                'transmission': transmission, 'owner': owner,
                'torque': torque, 'max_torque_rpm': max_torque_rpm
            }])
            
            input_df['year_sq'] = input_df['year'] ** 2
            input_df['power_per_engine'] = input_df['max_power'] / input_df['engine']
            input_df['name'] = input_df['name'].apply(lambda x: str(x).split()[0])
            
            cat_cols = ['name', 'fuel', 'seller_type', 'transmission', 'owner', 'seats']
            input_ohe = pd.get_dummies(input_df, columns=cat_cols, drop_first=True)
            input_final = input_ohe.reindex(columns=expected_columns, fill_value=0)
            
            try:
                input_scaled = scaler.transform(input_final)
                prediction = model.predict(input_scaled)
                st.success(f'Предсказанная цена: {prediction[0]:,.0f} рублей')
            except Exception as e:
                st.error(f'Ошибка при предсказании: {e}')
