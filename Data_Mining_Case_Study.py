import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')

print("Dataset loaded successfully!")
print("Number of rows and columns:", train_df.shape)

"""### Display Dataset"""

# train_df.head()
train_df[['Gender',
          'Education',
          'ApplicantIncome',
          'LoanAmount',
          'Credit_History',
          'Loan_Status']].head()

"""### Check Missing Values"""

train_df.isnull().sum()

"""Handling Missing Values:"""

for col in train_df.columns:
    if train_df[col].dtype == 'object':
        train_df[col].fillna(train_df[col].mode()[0], inplace=True)
    else:
        train_df[col].fillna(train_df[col].median(), inplace=True)

print("Missing values after cleaning:\n", train_df.isnull().sum().sum())

"""### Data Cleaning (Duplicates & Encoding)"""

train_df.drop_duplicates(inplace=True)

from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
categorical_cols = train_df.select_dtypes(include=['object']).columns

for col in categorical_cols:
    train_df[col] = le.fit_transform(train_df[col])

train_df.drop('Loan_ID', axis=1, inplace=True)

print("Data Cleaning Complete. Current Shape:", train_df.shape)

"""## STEP 2 — Measures of Similarity and Dissimilarity

### SIMILARITY MEASURES

#### 1. Cosine Similarity
"""

from sklearn.metrics.pairwise import cosine_similarity

sample_data = train_df.iloc[:5][['ApplicantIncome', 'LoanAmount']]

cosine_sim = cosine_similarity(sample_data)
print("Cosine Similarity Matrix:\n")
print(cosine_sim)

"""#### 2. Pearson Correlation Coefficient"""

pearson_corr = train_df.drop('Cluster', axis=1, errors='ignore').corr(method='pearson')
print("Pearson Correlation Matrix (First 5 rows and columns):\n")
print(pearson_corr.iloc[:5, :5])

"""### DISSIMILARITY MEASURES

#### 3. Euclidean Distance
"""

from sklearn.metrics.pairwise import euclidean_distances

sample_data = train_df.iloc[:5][['ApplicantIncome', 'LoanAmount']]

euclidean_dist = euclidean_distances(sample_data)
print("Euclidean Distance Matrix:\n")
print(euclidean_dist)

"""#### 4. Manhattan Distance"""

from sklearn.metrics.pairwise import manhattan_distances

manhattan_dist = manhattan_distances(sample_data)
print("Manhattan Distance Matrix:\n")
print(manhattan_dist)

"""## STEP 3 — Classification / Prediction

### Split Data
"""

from sklearn.model_selection import train_test_split

X = train_df.drop('Loan_Status', axis=1)
y = train_df['Loan_Status']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Data split into training and testing sets successfully!")

"""### Train Model (Decision Tree)"""

from sklearn.tree import DecisionTreeClassifier
model = DecisionTreeClassifier(max_depth=4, random_state=42)
model.fit(X_train, y_train)
print("Decision Tree Model Trained Successfully!")

"""### Predict and Calculate Accuracy"""

from sklearn.metrics import accuracy_score, confusion_matrix
pred = model.predict(X_test)
accuracy = accuracy_score(y_test, pred)
print(f"Accuracy of Decision Tree: {accuracy * 100:.2f}%")

"""### Confusion Matrix"""

cm = confusion_matrix(y_test, pred)
plt.figure(figsize=(5,3))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix - Decision Tree")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

"""### Naive Bayes Classification"""

from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import classification_report
nb_model = GaussianNB()
nb_model.fit(X_train, y_train)
nb_pred = nb_model.predict(X_test)
nb_accuracy = accuracy_score(y_test, nb_pred)
print(f"Accuracy of Naive Bayes: {nb_accuracy * 100:.2f}%")
nb_cm = confusion_matrix(y_test, nb_pred)
plt.figure(figsize=(5,3))
sns.heatmap(nb_cm, annot=True, fmt='d', cmap='Oranges')
plt.title("Confusion Matrix - Naive Bayes")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
print("Classification Report - Naive Bayes:")
print(classification_report(y_test, nb_pred))

"""## STEP 4 — Clustering & Outlier Analysis
### Clustering using K-Means
"""

from sklearn.cluster import KMeans
X_cluster = train_df[['ApplicantIncome', 'LoanAmount']]
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
train_df['Cluster'] = kmeans.fit_predict(X_cluster)
plt.figure(figsize=(6,4))
plt.scatter(X_cluster['ApplicantIncome'], X_cluster['LoanAmount'],
            c=train_df['Cluster'], cmap='viridis')
plt.title("K-Means Clustering (Income vs Loan Amount)")
plt.xlabel("Applicant Income")
plt.ylabel("Loan Amount")
plt.show()

"""### Outlier Detection"""

plt.figure(figsize=(10,3))
plt.subplot(1, 2, 1)
sns.boxplot(data=train_df, x='ApplicantIncome', color='lightblue')
plt.title("Outliers in Applicant Income")
plt.subplot(1, 2, 2)
sns.boxplot(data=train_df, x='LoanAmount', color='lightgreen')
plt.title("Outliers in Loan Amount")
plt.show()

"""## STEP 5 — Visualization
### Correlation Heatmap
"""

plt.figure(figsize=(10,6))
sns.heatmap(train_df.drop('Cluster', axis=1).corr(),
            annot=True, cmap='RdYlGn', fmt='.2f')
plt.title("Correlation Heatmap")
plt.show()

"""### Histogram for Data Distribution"""

plt.figure(figsize=(6,4))
plt.hist(train_df['ApplicantIncome'], bins=20, color='skyblue', edgecolor='black')
plt.title("Distribution of Applicant Income")
plt.xlabel("Income")
plt.ylabel("Frequency")
plt.show()