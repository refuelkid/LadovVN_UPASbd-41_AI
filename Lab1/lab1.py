import re
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

pd.set_option("display.precision", 2)

data = pd.read_csv('titanic_train.csv', index_col='PassengerId')
print(data.head(5))
print(data.describe())

print(data[(data['Embarked'] == 'C') & (data.Fare > 200)].head())
print(
    data[(data['Embarked'] == 'C') & (data['Fare'] > 200)]
    .sort_values(by='Fare', ascending=False)
    .head()
)

def age_category(age):
    '''
    < 30 -> 1
    >= 30, <55 -> 2
    >= 55 -> 3
    '''
    if age < 30:
        return 1
    elif age < 55:
        return 2
    elif age >= 55:
        return 3

age_categories = [age_category(age) for age in data.Age]
data['Age_category'] = age_categories
data['Age_category'] = data['Age'].apply(age_category)

# 1. Сколько мужчин / женщин было на борту?
print("1. Пол:\n", data['Sex'].value_counts())

# 2. Распределение Pclass (всего / по полу) и сколько людей из второго класса было на борту
print("2. Pclass всего:\n", data['Pclass'].value_counts())
print("2. Pclass по полу:\n", pd.crosstab(data['Sex'], data['Pclass']))

# 3. Медиана и стандартное отклонение Fare (округление до 2 знаков)
print(f"3. Медиана Fare: {data['Fare'].median():.2f}, std Fare: {data['Fare'].std():.2f}")

# 4. Правда ли, что средний возраст выживших выше, чем у умерших?
print("4. Средний возраст (0 - умерли, 1 - выжили):\n", data.groupby('Survived')['Age'].mean())

# 5. Доли выживших среди < 30 лет и > 60 лет
young_surv = data[data['Age'] < 30]['Survived'].mean() * 100
old_surv = data[data['Age'] > 60]['Survived'].mean() * 100
print(f"5. Выжили (< 30): {young_surv:.1f}%, выжили (> 60): {old_surv:.1f}%")

# 6. Доли выживших среди мужчин и женщин
print("6. Выживаемость по полу (%):\n", (data.groupby('Sex')['Survived'].mean() * 100).round(1))

# 7. Наиболее популярное имя среди пассажиров мужского пола
male_names = (
    data[data['Sex'] == 'male']['Name']
    .str.split('.').str[1]
    .str.replace(r'\(.*?\)', '', regex=True)
    .str.strip()
    .str.split().str[0]
)
print("7. Топ мужских имён:\n", male_names.value_counts().head(5))

# 8. Зависимость среднего возраста мужчин / женщин от Pclass
print("8. Средний возраст по полу и классу:\n", data.pivot_table(values='Age', index='Sex', columns='Pclass', aggfunc='mean').round(2))
print("8. Средний возраст по классу:\n", data.groupby('Pclass')['Age'].mean().round(2))