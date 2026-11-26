import pandas as pd
import numpy as np

zomato = pd.read_csv(
    r"C:\Users\khush\GenAI\Zomato_Kolkata_Restaurants.csv"
)

print(zomato.shape)

print("Duplicates:", zomato.duplicated().sum())

zomato.drop_duplicates(inplace=True)

print(zomato.isnull().sum())

text_columns = [
    'Timing',
    'KnownFor',
    'PopularDishes',
    'PeopleKnownFor'
]

for col in text_columns:
    zomato[col] = zomato[col].fillna('Unknown')

zomato.columns = zomato.columns.str.strip()

zomato['Name'] = zomato['Name'].str.strip().str.title()

zomato['Cuisines'] = zomato['Cuisines'].str.strip()

zomato['Area'] = zomato['Area'].str.strip()

zomato['Full_Address'] = zomato['Full_Address'].str.strip()

zomato['Dinner Ratings'] = pd.to_numeric(
    zomato['Dinner Ratings'],
    errors='coerce'
)

zomato['Delivery Ratings'] = pd.to_numeric(
    zomato['Delivery Ratings'],
    errors='coerce'
)

zomato['Dinner Ratings'] = pd.to_numeric(
    zomato['Dinner Ratings'],
    errors='coerce'
)

zomato['Delivery Ratings'] = pd.to_numeric(
    zomato['Delivery Ratings'],
    errors='coerce'
)

zomato['Dinner Ratings'] = zomato['Dinner Ratings'].fillna(
    zomato['Delivery Ratings']
)

zomato['Delivery Ratings'] = zomato['Delivery Ratings'].fillna(
    zomato['Dinner Ratings']
)
zomato['Dinner Ratings'] = zomato['Dinner Ratings'].fillna(
    zomato['Dinner Ratings'].median()
)

zomato['Delivery Ratings'] = zomato['Delivery Ratings'].fillna(
    zomato['Delivery Ratings'].median()
)
print("\nMissing values after cleaning:")
print(zomato.isnull().sum())

print("\nFinal shape:", zomato.shape)
print(zomato.head())


zomato.to_csv(
    r"C:\Users\khush\GenAI\Zomato_Kolkata_Cleaned.csv",
    index=False
)

print("Cleaned dataset saved successfully!")