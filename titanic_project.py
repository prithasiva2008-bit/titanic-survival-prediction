# ============================================
# 🚢 TITANIC SURVIVAL PREDICTION PROJECT
# Full Beginner-Friendly Code
# Copy this into Google Colab and run each step!
# ============================================


# ============================================
# STEP 1: IMPORT TOOLS
# ============================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

print("✅ All tools imported successfully!")


# ============================================
# STEP 2: LOAD THE DATASET
# ============================================
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)

print("✅ Dataset loaded!")
print("Shape (rows, columns):", df.shape)


# ============================================
# STEP 3: EXPLORE THE DATA
# ============================================
print("\n--- First 5 Rows ---")
print(df.head())

print("\n--- Column Names ---")
print(df.columns.tolist())

print("\n--- Basic Statistics ---")
print(df.describe())

print("\n--- Missing Values ---")
print(df.isnull().sum())


# ============================================
# STEP 4: VISUALIZE THE DATA
# ============================================

# Chart 1: How many people survived?
plt.figure(figsize=(6, 4))
sns.countplot(x='Survived', data=df, palette='Set2')
plt.title('Survival Count (0 = No, 1 = Yes)')
plt.xlabel('Survived')
plt.ylabel('Count')
plt.show()

# Chart 2: Survival by Gender
plt.figure(figsize=(6, 4))
sns.countplot(x='Sex', hue='Survived', data=df, palette='Set1')
plt.title('Survival by Gender')
plt.xlabel('Gender')
plt.ylabel('Count')
plt.show()

# Chart 3: Survival by Passenger Class
plt.figure(figsize=(6, 4))
sns.countplot(x='Pclass', hue='Survived', data=df, palette='Set3')
plt.title('Survival by Passenger Class')
plt.xlabel('Class (1 = First, 2 = Second, 3 = Third)')
plt.ylabel('Count')
plt.show()

# Chart 4: Age Distribution
plt.figure(figsize=(8, 4))
df['Age'].dropna().hist(bins=30, color='steelblue', edgecolor='black')
plt.title('Age Distribution of Passengers')
plt.xlabel('Age')
plt.ylabel('Count')
plt.show()

print("✅ Charts displayed!")


# ============================================
# STEP 5: CLEAN THE DATA
# ============================================

# Fill missing Age with the average age
df['Age'].fillna(df['Age'].median(), inplace=True)

# Fill missing Embarked with the most common value
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

# Drop the Cabin column (too many missing values)
df.drop(columns=['Cabin'], inplace=True)

# Convert Gender to numbers (male=0, female=1)
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

# Convert Embarked to numbers
df['Embarked'] = df['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})

print("✅ Data cleaned!")
print("Missing values after cleaning:")
print(df.isnull().sum())


# ============================================
# STEP 6: PREPARE DATA FOR MACHINE LEARNING
# ============================================

# Choose the columns (features) we'll use to predict
features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']

X = df[features]  # Input data (what we know)
y = df['Survived']  # Output data (what we want to predict)

# Split data into training (80%) and testing (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("✅ Data prepared!")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# ============================================
# STEP 7: BUILD AND TRAIN THE MODEL
# ============================================

# Create the model
model = LogisticRegression(max_iter=200)

# Train the model
model.fit(X_train, y_train)

print("✅ Model trained!")


# ============================================
# STEP 8: EVALUATE THE MODEL
# ============================================

# Make predictions
y_pred = model.predict(X_test)

# Check accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"\n🎯 Model Accuracy: {accuracy * 100:.2f}%")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Did Not Survive', 'Survived'],
            yticklabels=['Did Not Survive', 'Survived'])
plt.title('Confusion Matrix')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.show()

print("✅ Evaluation complete!")


# ============================================
# STEP 9: MAKE A PREDICTION ON A NEW PASSENGER
# ============================================

# Let's predict survival for a made-up passenger:
# - 3rd class, male, age 22, no siblings, no parents, fare $7, embarked at S
new_passenger = pd.DataFrame({
    'Pclass': [3],
    'Sex': [0],       # 0 = male
    'Age': [22],
    'SibSp': [0],
    'Parch': [0],
    'Fare': [7.25],
    'Embarked': [0]   # 0 = S
})

prediction = model.predict(new_passenger)
result = "✅ SURVIVED" if prediction[0] == 1 else "❌ DID NOT SURVIVE"
print(f"\n🔮 Prediction for new passenger: {result}")


# ============================================
# 🎉 CONGRATULATIONS! YOU BUILT YOUR FIRST
#    DATA SCIENCE PROJECT!
# ============================================
print("\n🎉 Project Complete! You just built your first Data Science project!")
print("You learned:")
print("  ✅ How to load and explore data")
print("  ✅ How to visualize data with charts")
print("  ✅ How to clean and prepare data")
print("  ✅ How to train a Machine Learning model")
print("  ✅ How to evaluate and use the model")
