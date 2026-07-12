import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,f1_score, precision_score ,recall_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler , LabelEncoder
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# load the dataset 
df = pd.read_csv("loan_approval_dataset.csv")

# basic info and check for missing values

print(df.head())
print(df.describe())
print(df.info())
print(df.isnull().sum())

df.columns = df.columns.str.strip()  # removal of unwanted spaces from column names

# droping  loan id column as it is not useful for prediction

df.drop("loan_id", axis=1, inplace=True)

# meraging some columns to no. of col to reduce complexity of dataset

df['total_assets'] = (df['residential_assets_value'] + df['commercial_assets_value'] 
                       + df['luxury_assets_value']+ df['bank_asset_value'])

df["loan_income_ratio"]= df["loan_amount"] / df["total_assets"]

df["asset_loan_ratio"]= df["total_assets"] / df["loan_amount"]


# Encoding :- to covert object type data into numerical data for ml models understanding

le = LabelEncoder()

df['education']= le.fit_transform(df['education'])

df['self_employed']= le.fit_transform(df['self_employed'])

df['loan_status']= le.fit_transform(df['loan_status'])

# visualization 

# 1. Distribution of loan status

plt.figure(figsize=(8, 6))
sns.countplot(x='loan_status', data=df, palette='Set2')
plt.title('Distribution of Loan Status')
plt.xlabel('Loan Status')
plt.ylabel('Count')
plt.show()

# 2. income vs loan amount

plt.figure(figsize=(8, 6))
sns.boxplot(x='loan_status', y='income_annum', data=df, palette='Set2')
plt.title('Income vs Loan Status')
plt.show()

# 3. CIBIL score vs loan status

plt.figure(figsize = (7,4))
sns.boxplot(x='loan_status', y='cibil_score', data=df, palette='Set2')
plt.title('CIBIL Score vs Loan Status')
plt.show()


# 4. correlation Heatmap

plt.figure(figsize=(12,8))
sns.heatmap(df.corr(), annot= True, cmap="coolwarm" , fmt= ".2f")
plt.title("Correlation Heatmap")
plt.show()

# train test split 

X = df.drop("loan_status", axis =1)
y = df['loan_status']

X_train ,X_test , y_train  ,y_test =train_test_split(X,y,random_state=42,test_size=0.20, stratify=y)

# scaling :- it is done to made different numerical data near in values so ml model do not confuse with large difference in values.

scaler  = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("training data :" , X_train)
print("testing data :", X_test)

# creating model :

models = {
    "Logistic Regression" : LogisticRegression(max_iter=1000),
    "Decision Tree" : DecisionTreeClassifier(random_state=42),
    "Random Forest" : RandomForestClassifier(random_state=42),
    "KNN" : KNeighborsClassifier(n_neighbors = 5),
    "SVM" : SVC(probability= True , random_state=42)
}

# train and compare a model

results =[]

for name , model in models.items():
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test , y_pred)

    precision = precision_score(y_test , y_pred)

    recall = recall_score(y_test , y_pred)

    f1 = f1_score(y_test , y_pred)

    results.append({
        "Model" : name ,
        "Accuracy" : accuracy,
        "Precision" : precision,
        "Recall" : recall ,
        "F1 Score" : f1
    })

# comparison of models

result_df = pd.DataFrame(results)

result_df = result_df.sort_values(by="Accuracy", ascending= False)
print(result_df)

# best model 

best_model = result_df.iloc[0]["Model"]
print(" BEST MODEL IS : ", best_model)

perfect_model = models[best_model]

plt.figure(figsize= (8,5))

sns.barplot(data = result_df, x = "Accuracy", y = "Model")

plt.title("model comparison")

plt.xlim(0,1)

plt.show()

# model evaluation & saving result

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report, roc_auc_score,roc_curve

import joblib

lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
y_pred = lr.predict(X_test)

# confusion matrix :- It shows how many times your predicted result is true and how many times the predicted result was true but the real result was false.
#  When you predict false, then it is false or it is true. 

cm = confusion_matrix(y_test ,y_pred)

ConfusionMatrixDisplay(confusion_matrix= cm ).plot(cmap = 'Blues')

plt.title("confusion matrix")
plt.show()

print("classification report :", classification_report(y_test,y_pred))

# ROC curve :- reciever operational characterstic curve

y_prob = lr.predict_proba(X_test)[:,1]

fpr , tpr , thresholds = roc_curve(y_test, y_prob)

plt.figure(figsize = (6,5))

plt.plot(fpr, tpr , label = "Logistic Regression")
plt.plot([0,1],[0,1],'r--')

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()

plt.show()

auc = roc_auc_score(y_test,y_prob)

print("ROC-AUC Score : " , auc)

# logistic regression coefficient

coef = pd.DataFrame({
    "Features" : X.columns,
    "Coefficient":lr.coef_[0]
})

coef = coef.sort_values(by="Coefficient", key=abs,ascending = False)

print("\n Coefficient Features :" , coef)

# plot for importance of Features

plt.figure(figsize=(8,6))

plt.barh(coef['Features'],coef['Coefficient'])

plt.xlabel("coefficient")
plt.ylabel("Features")

plt.title("  Features Importance (Logistic Regression)")
plt.gca().invert_yaxis()

plt.show()

# saving the model

joblib.dump(lr,"loan_approval_model.pkl")
joblib.dump(scaler , "Scaler.pkl")

print("successfully saved model and scaler !")

