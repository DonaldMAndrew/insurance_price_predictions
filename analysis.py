import pandas as pd
import numpy as np
import statsmodels.api as sm
import seaborn as sb
import matplotlib.pyplot as plt

#Load the insurance dataset
df=pd.read_csv("insurance.csv")



#Visualize the dataset
print(df.head())
print(df.info())


#Feature-Feature correlations
htmp=sb.heatmap(df.corr(numeric_only=True), annot=True, vmin=-1, vmax=1, cmap="coolwarm")
plt.savefig("correlation_heatmap.png")
pplot=sb.pairplot(df)
plt.savefig("correlation_pairplot.png")


#The most correlated features against charges is age and BMI
#Using BMI for the analysis
X=sm.add_constant(df["bmi"])
y=df["charges"]
model=sm.OLS(y,X).fit()
print(model.summary())
res=model.summary().as_text()

with open("Regression.txt", "w") as f:
    f.write(res)