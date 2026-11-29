import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV

plt.rcParams.update({'font.size': 8})

@st.cache_resource
def load_artifacts():
    with open('model.pkl', 'rb') as f:
        artifacts = pickle.load(f)
    return artifacts['model'], artifacts['scaler'], artifacts['columns']

model_template, scaler, expected_columns = load_artifacts()

st.set_page_config(page_title='Car Price Prediction', layout='wide')
st.title('Предсказание стоимости подержанного автомобиля')

st.header('1. Загрузка данных и обучение')
uploaded_file = st.file_uploader('Загрузите CSV-файл', type='csv')

if uploaded_file is not None:
    df_user = pd.read_csv(uploaded_file, encoding='cp1251')
    df_user.columns = df_user.columns.str.strip()
    
    if 'selling_price' in df_user.columns:
        
        initial_rows = len(df_user)
        df_user = df_user.drop_duplicates(keep='first').reset_index(drop=True)
        st.info(f'Удалено дубликатов: {initial_rows - len(df_user)}')

        def needs_conversion(df, col):
            if col not in df.columns:
                return False
            if pd.api.types.is_numeric_dtype(df[col]):
                return df[col].isna().any()
            return True

        def turn_to_float(df, columns):
            for col in columns:
                if col in df.columns:
                    cleaned = df[col].astype(str).str.replace(r'[^0-9.]', '', regex=True)
                    df[col] = pd.to_numeric(cleaned.replace('', np.nan), errors='coerce')
            return df

        def turn_to_float_torque(df):
            if 'torque' not in df.columns:
                return df
            
            new_feature = (
                df['torque'].astype(str)
                .str.replace('at', '@', regex=True)
                # Исправлено регулярное выражение: экранируем дефис внутри квадратных скобок или ставим его в конец
                .str.replace(r'[^0-9/@.\-]', '', regex=True) 
                .str.replace(',', '.', regex=True)
                .str.extract(r'([\d.]+)\s*[@/\-]\s*([\d.]+)')
            )
            df['torque'] = pd.to_numeric(new_feature[0], errors='coerce')
            df['max_torque_rpm'] = pd.to_numeric(new_feature[1], errors='coerce')
            return df

        st.header('2. Предобработка данных')
        
        try:
            cols_to_float = ['mileage', 'engine', 'max_power']
            cols_need_fix = [c for c in cols_to_float if needs_conversion(df_user, c)]
            if cols_need_fix:
                df_user = turn_to_float(df_user, cols_need_fix)
            st.success('Числовые признаки очищены')
        except Exception as e:
            st.error(f'Ошибка очистки числовых признаков: {e}')

        try:
            if 'torque' in df_user.columns and (
                not pd.api.types.is_numeric_dtype(df_user['torque']) or 
                df_user['torque'].isna().any() or 
                'max_torque_rpm' not in df_user.columns
            ):
                df_user = turn_to_float_torque(df_user)
            st.success('Torque обработан успешно')
        except Exception as e:
            st.error(f'Ошибка обработки torque: {e}')

        try:
            if 'engine' in df_user.columns and 'seats' in df_user.columns:
                for col in ['engine', 'seats']:
                    # Безопасно приводим к числу, затем используем nullable-тип Int64
                    df_user[col] = pd.to_numeric(df_user[col], errors='coerce').astype('Int64')
            st.success('Столбцы engine и seats приведены к типу int')
        except Exception as e:
            st.warning(f'Не удалось привести engine/seats к целым числам: {e}')

        try:
            cols_to_fill = ['mileage', 'engine', 'max_power', 'torque', 'seats', 'max_torque_rpm']
            existing_cols = [c for c in cols_to_fill if c in df_user.columns]
            
            numeric_existing = [col for col in existing_cols if pd.api.types.is_numeric_dtype(df_user[col])]
            
            missing_counts = df_user[numeric_existing].isna().sum()
            
            if missing_counts.any():
                medians = df_user[numeric_existing].median()
                df_user[numeric_existing] = df_user[numeric_existing].fillna(medians)
                st.success(f'Пропуски заполнены медианными значениями для: {list(missing_counts[missing_counts > 0].index)}')
            else:
                st.success('Пропусков в числовых признаках не обнаружено.')
        except Exception as e:
            st.error(f'Ошибка при заполнении пропусков: {e}')

        st.header('2. Разведочный анализ данных (EDA)')
        
        col_eda1, col_eda2 = st.columns(2)

        with col_eda1:
            st.subheader('Матрица корреляций (Спирмен)')
            numeric_cols = df_user.select_dtypes(include=['int64', 'float64']).columns
            corr_matrix = df_user[numeric_cols].corr(method='spearman')
            fig_corr, ax_corr = plt.subplots(figsize=(6, 5))
            sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', ax=ax_corr, cbar_kws={'shrink': .8}, annot_kws={"size": 6})
            plt.xticks(rotation=45, ha='right')
            st.pyplot(fig_corr)

        with col_eda2:
            st.subheader('Распределение числовых признаков')
            df_user.select_dtypes(include=['int64', 'float64']).plot(kind='box', subplots=True, layout=(3, 3), figsize=(8, 6))
            st.pyplot(plt.gcf())

        st.subheader('Средняя цена по категориальным признакам')
        cat_cols = df_user.drop('name', axis=1, errors='ignore').select_dtypes(include=['object']).columns
        cat_cols_to_plot = [col for col in cat_cols if col in ['fuel', 'seller_type', 'transmission', 'owner']]
        if cat_cols_to_plot:
            fig_bar, axes = plt.subplots(2, 2, figsize=(8, 4))
            axes = axes.flatten()
            for i, col in enumerate(cat_cols_to_plot):
                sns.barplot(data=df_user, x=col, y='selling_price', hue=col, legend=False, ax=axes[i], palette='Set2')
                axes[i].set_title(f'Средняя цена по: {col}', fontsize=9)
                axes[i].set_xlabel('', fontsize=8)
                axes[i].set_ylabel('Средняя цена', fontsize=8)
                axes[i].tick_params(axis='x', rotation=45, labelsize=7)
                axes[i].tick_params(axis='y', labelsize=7)
            plt.tight_layout()
            st.pyplot(fig_bar)

        st.header('3. Обучение модели на загруженных данных')
        
        X_user = df_user.drop(columns=['selling_price'])
        y_user = df_user['selling_price']
        
        X_user['year_sq'] = X_user['year'] ** 2
        X_user['power_per_engine'] = X_user['max_power'] / X_user['engine']
        X_user['name'] = X_user['name'].apply(lambda x: str(x).split()[0])
        
        cat_cols_model = ['name', 'fuel', 'seller_type', 'transmission', 'owner', 'seats']
        X_user_ohe = pd.get_dummies(X_user, columns=cat_cols_model, drop_first=True)
        X_user_final = X_user_ohe.reindex(columns=expected_columns, fill_value=0)
        
        X_user_scaled = scaler.transform(X_user_final) 
        
        model_template.fit(X_user_scaled, y_user)
        best_model = model_template.best_estimator_
        
        y_pred = best_model.predict(X_user_scaled)
        r2 = r2_score(y_user, y_pred)
        mse = mean_squared_error(y_user, y_pred)
        
        st.success('Модель обучена на загруженных данных!')
        col_m1, col_m2 = st.columns(2)
        col_m1.metric('Коэффициент детерминации', f'{r2:.3f}')
        col_m2.metric('MSE', f'{mse:,.0f}')
        
        st.header('4. Важность признаков')
        coef = best_model.coef_
        weights = pd.DataFrame({'Feature': expected_columns, 'Weight': coef})
        weights['AbsWeight'] = weights['Weight'].abs()
        weights = weights.sort_values(by='AbsWeight', ascending=False).head(5)
        
        fig_w, ax_w = plt.subplots(figsize=(6, 2)) 
        sns.barplot(x='Weight', y='Feature', data=weights, ax=ax_w, palette='coolwarm')
        plt.title('Топ-5 самых важных признаков', fontsize=10)
        ax_w.tick_params(labelsize=8)
        st.pyplot(fig_w)

        st.header('5. Прогноз стоимости')
        with st.form('input_form'):
            col1, col2, col3 = st.columns(3)
            with col1:
                year = st.number_input('Год выпуска', min_value=1990, max_value=2024, value=2015)
                km_driven = st.number_input('Пробег (км)', min_value=0, value=50000)
                name = st.text_input('Название (Бренд и модель)', 'Maruti Swift')
            with col2:
                engine = st.number_input('Объем двигателя', min_value=600, max_value=4000, value=1200)
                max_power = st.number_input('Мощность (л.с.)', min_value=30.0, max_value=400.0, value=80.0)
                mileage = st.number_input('Пробег на литр', min_value=0.0, max_value=50.0, value=20.0)
            with col3:
                seats = st.selectbox('Количество мест', [4, 5, 6, 7, 8])
                fuel = st.selectbox('Тип топлива', ['Petrol', 'Diesel', 'LPG', 'CNG'])
                seller_type = st.selectbox('Тип продавца', ['Individual', 'Dealer', 'Trustmark Dealer'])
                transmission = st.selectbox('Коробка передач', ['Manual', 'Automatic'])
                owner = st.selectbox('Владелец', ['First Owner', 'Second Owner', 'Third Owner', 'Fourth & Above Owner'])
                torque = st.number_input('Крутящий момент', min_value=0.0, value=150.0)
                max_torque_rpm = st.number_input('Макс. обороты', min_value=0.0, value=2000.0)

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
                    prediction = best_model.predict(input_scaled)
                    st.success(f'Предсказанная цена: {prediction[0]:,.0f} рублей')
                except Exception as e:
                    st.error(f'Ошибка: {e}')
    else:
        st.warning('В файле нет колонки "selling_price".')
