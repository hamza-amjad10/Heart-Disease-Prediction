import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
from sklearn.metrics import confusion_matrix,accuracy_score,classification_report
from imblearn.pipeline import Pipeline as ImbPipeline



df=pd.read_csv("framingham.csv",)
print(df.shape)


# ecucation is invalid column in this prediction
df.drop("education",axis=1,inplace=True)

# first do trai test split
X=df.drop("TenYearCHD",axis=1)
Y=df["TenYearCHD"]


X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42)

sns.histplot(df["totChol"],kde=True) # normal bell shape data
plt.show()

print(df['totChol'].skew()) # skewness of this column is bit right skew so we will use mean for this
print(df['BMI'].skew())
print(df['heartRate'].skew())
print(df["glucose"].skew()) # extremest skew 





#  print(df.head())
numeric_columns=["cigsPerDay","BPMeds","BMI","heartRate","glucose"]
impute_mean=["totChol"]

mean_impute_column=Pipeline([
    ("mean_imputer",SimpleImputer(strategy="mean")),
    ("sacler",StandardScaler())
])
median_impute_column=Pipeline([
    ("imputer",SimpleImputer(strategy="median")),
    ("sacler",StandardScaler())

])

preprocessor=ColumnTransformer([
    ("numeric_columns",median_impute_column,numeric_columns),
    ("mean_column",mean_impute_column,impute_mean)
])



pipeline = ImbPipeline([
    ("preprocessor", preprocessor),
    ("smote", SMOTE()),
    ("model", LogisticRegression())
    # ("model", DecisionTreeClassifier())
    # ("model", RandomForestClassifier())
    # ("model", KNeighborsClassifier()) 
    # ("model", GaussianNB())
    # ("model", XGBClassifier())
])

pipeline.fit(X_train,Y_train)


y_predict=pipeline.predict(X_test)

print(y_predict)

print(f"Confusion matrix is: {confusion_matrix(Y_test,y_predict)}")
print(f"Classification report is: {classification_report(Y_test,y_predict)}")
print(f" Accuracy score is: {accuracy_score(Y_test,y_predict)}")



joblib.dump(pipeline, "pipeline.pkl")


