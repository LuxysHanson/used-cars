# Предварительная обработка и очистка данных

import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

# Подгрузка данных
df = pd.read_csv('data/autos.csv')
print(f"Загруженные данные - {df.shape}\n")

# Удаление столбца index (просто порядковый номер)
df = df.drop('index', axis=1)

# Удаление столбца nrOfPictures (однородные записи - 0)
df = df.drop('nrOfPictures', axis=1)

# Удаление столбца seller (однородные записи - privat)
df = df.drop('seller', axis=1)

# Удаление столбца postalCode (почтовый индекс)
df = df.drop('postalCode', axis=1)

# Удаление столбца offerType (кроме 4 записяй, остальные однородные записи)
df = df.drop('offerType', axis=1)

print(f"После удаления не нужных столбцов - {df.shape}\n")

# Перевод даты в Pandas Datetime
df['dateCrawled'] = pd.to_datetime(df.dateCrawled)
df['dateCreated'] = pd.to_datetime(df.dateCreated)
df['lastSeen'] = pd.to_datetime(df.lastSeen)

# Удаление дубликатов
df_clean = df.drop_duplicates()
print(f"Размер до удаления дубликатов: {df.shape}")
print(f"Размер после удаления дубликатов: {df_clean.shape}\n")

# В категориальных признаках заполняем пропуски категориями 'andere' (other - на англ)
df_clean.fillna({'notRepairedDamage': 'andere'}, inplace=True)
df_clean.fillna({'gearbox': 'andere'}, inplace=True)
df_clean.fillna({'vehicleType': 'andere'}, inplace=True)
df_clean.fillna({'fuelType': 'andere'}, inplace=True)
df_clean.fillna({'model': 'andere'}, inplace=True)

# В признаке "Коробка передач" убираем категорию - andere (маленькое количество)
df_clean = df_clean.query("gearbox != 'andere'")

# Создать новый столбец age 
current_year = datetime.now().year
df_clean['age'] = current_year - df_clean['yearOfRegistration']

# Ограничение по возрасту автомобиля текущий год и промежуток 45 лет
mask_year = df_clean['yearOfRegistration'].between(current_year - 45, current_year)
df_clean = df_clean[mask_year]

print(f"Размер после фильтра по возрасту: {df_clean.shape}\n")

# Ограничение по мощности л.с. от 60 (малолитражные и компактные автомобили) до 630 (в лощидиных силах)
df_clean = df_clean[df_clean['powerPS'].between(60, 630)]

print(f"Размер после фильтра по мощности: {df_clean.shape}\n")

# По цене автомобиля органичения - от 500 и до 100 000
df_clean = df_clean[df_clean['price'].between(500, 100_000)]

print(f"Размер после фильтра по цене: {df_clean.shape}\n")

# Удаление столбцов
df_clean.drop(['dateCreated', 'name', 'dateCrawled', 'lastSeen', 'yearOfRegistration'], axis=1, inplace=True)
print(f"Размер после удаления столбцов: {df_clean.shape}\n")


# Save metadata (bounds/categories)
stats, categories = {}, {}

numeric_cols = df_clean.select_dtypes(include=['number']).columns.tolist()
for numeric_col in numeric_cols:
    stats[numeric_col] = {
        "min": float(df_clean[numeric_col].min()),
        "max": float(df_clean[numeric_col].max()),
        "p01": float(df_clean[numeric_col].quantile(0.01)),
        "p99": float(df_clean[numeric_col].quantile(0.99)),
    }

categorical_cols = df_clean.select_dtypes(include=['object']).columns.tolist()
for categorical_col in categorical_cols:
    categories[categorical_col] = sorted(df_clean[categorical_col].str.lower().unique().tolist())

with open("models/metadata.json", "w") as f:
    json.dump(
        {
            "bounds": stats,
            "categories": categories,
        },
        f,
        indent=2
    )

print(f"Meta данные сохранились в файле - models/metadata.json.\n")

df_clean.to_csv('data/autos_train.csv', index=False)
print(f"Данные сохранились в файле - autos_train.csv.\n")


# Обработка категориальных признаков через LabelEncoder
label_encoder = LabelEncoder()
for categorical_feature in categorical_cols:
    df_clean[categorical_feature] = label_encoder.fit_transform(df_clean[categorical_feature])


# Создание объекта StandardScaler и обучение, преобразование данных
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_clean[numeric_cols])
df_clean[numeric_cols] = X_scaled

df_clean.to_csv('data/autos_clean.csv', index=False)
print(f"Данные сохранились в файле - autos_clean.csv.\n")
print(f"Предварительная обработка и очистка данных завершена!")