# DS_project

## AIM:
To perform data preprocessing, feature transformation, scaling, and visualization on the tips dataset using Python, Seaborn, Matplotlib, and Scikit-learn.

## Algorithm:

1. Import required libraries.
2. Load the tips dataset.
3. Check and remove null values.
4. Detect and remove outliers using IQR.
5. Apply log transformation on total_bill.
6. Scale tip feature using StandardScaler.
7. Visualize data using bar, box, scatter, line, histogram, and violin plots.
8. Interpret and record the results.

## Coding and Output:

```
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

```

```
df = sns.load_dataset("tips")
print("First 5 Rows:\n", df.head())

```
<img width="632" height="193" alt="image" src="https://github.com/user-attachments/assets/ecf72589-1d76-4a84-9684-917182297670" />

```
print("\nSum of Null Values:\n", df.isnull().sum())
```
<img width="229" height="247" alt="image" src="https://github.com/user-attachments/assets/a0a40d26-5d97-44da-8afa-b03946fbe19f" />

```
Q1 = df['total_bill'].quantile(0.25)
Q3 = df['total_bill'].quantile(0.75)
IQR = Q3 - Q1
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

outliers = df[(df['total_bill'] < lower) | (df['total_bill'] > upper)]
print("\nNumber of Outliers in total_bill:", outliers.shape[0])

df_no_outliers = df[(df['total_bill'] >= lower) & (df['total_bill'] <= upper)]
print("Shape after removing outliers:", df_no_outliers.shape)
```

<img width="426" height="61" alt="image" src="https://github.com/user-attachments/assets/8ee3093f-b03b-4c80-bc4d-ea95048d9ec3" />

```
df_no_outliers['log_total_bill'] = np.log(df_no_outliers['total_bill'])
print("\nFeature Transformation done using log(total_bill).")
```

<img width="565" height="41" alt="image" src="https://github.com/user-attachments/assets/5ec70e34-8374-421e-a0b8-ade5c4032af4" />

```
scaler = StandardScaler()
df_no_outliers['scaled_tip'] = scaler.fit_transform(df_no_outliers[['tip']])
print("\nFeature Scaling done using StandardScaler on 'tip'.")
```

<img width="566" height="33" alt="image" src="https://github.com/user-attachments/assets/584bcd89-ece2-495f-ad97-c2a37b05f88e" />

```
sns.set(style="whitegrid")

plt.figure(figsize=(6,4))
sns.barplot(x='day', y='total_bill', data=df_no_outliers, estimator=sum, palette='Blues_d')
plt.title("Total Bill by Day")
plt.show()
```

<img width="858" height="597" alt="image" src="https://github.com/user-attachments/assets/daf5a091-d334-48ab-9346-1051027f4c6c" />

```
plt.figure(figsize=(6,4))
sns.boxplot(x='smoker', y='tip', data=df_no_outliers, palette='Set2')
plt.title("Tip Amount by Smoking Status")
plt.show()
```

<img width="836" height="588" alt="image" src="https://github.com/user-attachments/assets/94cde6f9-1e3a-4b22-946f-383c871490ab" />

```
df_no_outliers['tip_percent'] = (df_no_outliers['tip'] / df_no_outliers['total_bill']) * 100
plt.figure(figsize=(6,4))
sns.scatterplot(x='size', y='tip_percent', data=df_no_outliers, hue='time', palette='coolwarm')
plt.title("Tip Percentage vs Party Size")
plt.show()
```
<img width="869" height="589" alt="image" src="https://github.com/user-attachments/assets/f844e8b8-06db-4a7b-b88e-9c312bf3c25d" />

```
plt.figure(figsize=(6,4))
sns.boxplot(x='sex', y='tip', data=df_no_outliers, palette='Pastel1')
plt.title("Tip Amount by Gender")
plt.show()
```
<img width="876" height="588" alt="image" src="https://github.com/user-attachments/assets/7b363f78-68b3-470a-a827-ac3afde71df5" />

```
plt.figure(figsize=(6,4))
sns.scatterplot(x='day', y='total_bill', data=df_no_outliers, hue='sex', palette='Set1')
plt.title("Total Bill vs Day")
plt.show()
```
<img width="951" height="600" alt="image" src="https://github.com/user-attachments/assets/0459f1f3-93a4-4059-a2a3-6687df195224" />

```
plt.figure(figsize=(6,4))
sns.histplot(x='total_bill', hue='time', data=df_no_outliers, kde=True, palette='Set2')
plt.title("Distribution of Total Bill by Time")
plt.show()
```

<img width="827" height="588" alt="image" src="https://github.com/user-attachments/assets/34841d77-dc12-44a0-8203-a8a9c762f361" />

```
avg_bill = df_no_outliers.groupby('size')['total_bill'].mean().reset_index()
plt.figure(figsize=(6,4))
sns.lineplot(x='size', y='total_bill', data=avg_bill, marker='o')
plt.title("Average Total Bill by Party Size")
plt.show()
```

<img width="805" height="587" alt="image" src="https://github.com/user-attachments/assets/68e01af7-bbfd-4529-83ff-a4ff601669bb" />

```
plt.figure(figsize=(6,4))
sns.boxplot(x='day', y='tip', data=df_no_outliers, palette='cool')
plt.title("Tip Distribution by Day")
plt.show()
```

<img width="806" height="601" alt="image" src="https://github.com/user-attachments/assets/8d92caa7-3b92-4713-9ce3-1013c058a7af" />

```
plt.figure(figsize=(6,4))
sns.violinplot(x='time', y='tip', data=df_no_outliers, palette='muted')
plt.title("Tip Amount by Time")
plt.show()
```

<img width="816" height="596" alt="image" src="https://github.com/user-attachments/assets/85d19f65-adf0-412b-bd76-30c79f888108" />

```
plt.figure(figsize=(6,4))
sns.scatterplot(x='total_bill', y='tip', data=df_no_outliers, hue='sex', palette='Set1')
plt.title("Correlation between Total Bill and Tip")
plt.show()

corr = df_no_outliers['total_bill'].corr(df_no_outliers['tip'])
print("\nCorrelation between total_bill and tip:", round(corr, 3))
```

<img width="836" height="645" alt="image" src="https://github.com/user-attachments/assets/151ac15c-0245-499a-8340-d39bcfc67d6c" />

## RESULT:

1. Successfully performed data preprocessing, feature transformation, and scaling.
2. Identified patterns and relationships through visual analysis.
3. Found that dinner and weekends (especially Saturday) have the highest total bills and tips.
4. Observed a strong positive correlation between total bill and tip amount.
