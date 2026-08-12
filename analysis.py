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
plt.close()
pplot=sb.pairplot(df)
plt.savefig("correlation_pairplot.png")
plt.close()

#The most correlated features against charges is age and BMI
#Using BMI for the analysis
X=sm.add_constant(df["bmi"])
y=df["charges"]
model=sm.OLS(y,X).fit()
print(model.summary())
res=model.summary().as_text()

with open("Regression.txt", "w") as f:
    f.write(res)



#Make predictions
bmis = [22.5, 18.2, 27.4, 31.0, 24.8, 19.6, 29.3, 21.4, 26.1, 35.5]
bmi_series=pd.Series(bmis, name="bmi")
x_pred=sm.add_constant(bmi_series)

predictions = model.predict(x_pred)

print(predictions)
sb.residplot(x=model.fittedvalues, y=y)
plt.savefig("Residual_plot")
plt.close()