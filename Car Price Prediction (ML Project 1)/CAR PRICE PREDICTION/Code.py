'''[Regression Based Project]'''
'''[Car Price Prediction]'''




'''[IMPORTING DATA]'''
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns 

df = pd.read_excel("C:/Users/Yash/Downloads/car data.xls")
print(df.head(3))

print("=========================================================================================================================================================")

'''Checking the null values'''
print(df.isnull().sum())

print("=========================================================================================================================================================")

print(df.info())


'''[Doing The Encoding of all object data type]'''
# For "Car_Name", we do label encoding

from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
print(le.fit_transform(df['Car_Name']))
df["Car_Name"] = pd.DataFrame(le.fit_transform(df['Car_Name']))
print(df.head(8))

print("=========================================================================================================================================================")
# For "Fuel_Type", we do Label encoder

le2 = LabelEncoder()
print(le2.fit_transform(df['Fuel_Type']))
df['Fuel_Type'] = pd.DataFrame(le2.fit_transform(df['Fuel_Type']))
print(df.head())
print("=========================================================================================================================================================")


# For "Seller_Type", we also do label encoding
le3 = LabelEncoder()
print(le3.fit_transform(df['Seller_Type']))
df['Seller_Type'] = pd.DataFrame(le3.fit_transform(df['Seller_Type']))
print(df.head())
print("=========================================================================================================================================================")


le4 = LabelEncoder()
print(le4.fit_transform(df['Transmission']))
df['Transmission'] = pd.DataFrame(le4.fit_transform(df['Transmission']))
print(df.head())


print("===========================================================Splitting the Input and Output data===========================================================")

x = df.iloc[:,:-1]
y = df['Selling_Price']

'''Scaling of input data'''
from sklearn.preprocessing import StandardScaler
ss = StandardScaler()
print(ss.fit_transform(x))

# Converting this array form of data into Dataframe

x = pd.DataFrame(ss.fit_transform(x), columns=x.columns)
print(x)

print("========================================================Train, Test and Split of input and output data===================================================")

from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)


'''Using all Supervised ML models'''
from sklearn.linear_model import LinearRegression, Lasso, Ridge, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR 
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor


sns.heatmap(data=df.corr(), annot=True)
plt.show()    # You can see that Our data is not linearly related

lr = LinearRegression()
lr.fit(x_train, y_train)
print(lr.score(x_train, y_train)*100, lr.score(x_test, y_test)*100)

ls = Lasso(alpha=1)
ls.fit(x_train, y_train)
print(ls.score(x_train, y_train)*100, ls.score(x_test, y_test)*100)

ri = Ridge(alpha=1)
ri.fit(x_train, y_train)
print(ri.score(x_train, y_train)*100, ri.score(x_test, y_test)*100)

en = ElasticNet(alpha=0.5)
en.fit(x_train, y_train)
print(en.score(x_train, y_train)*100, en.score(x_test, y_test)*100)

dt = DecisionTreeRegressor(max_depth=10)
dt.fit(x_train, y_train)
print(dt.score(x_train, y_train)*100, dt.score(x_test, y_test)*100)

rf = RandomForestRegressor(n_estimators=100)
rf.fit(x_train, y_train)
print(rf.score(x_train, y_train)*100, rf.score(x_test, y_test)*100)   # It is giving the best accuracy without overfitting

sv = SVR()
sv.fit(x_train, y_train)
print(sv.score(x_train, y_train)*100, sv.score(x_test, y_test)*100)

knn = KNeighborsRegressor(n_neighbors=10)
knn.fit(x_train, y_train)
print(knn.score(x_train, y_train)*100, knn.score(x_test, y_test)*100)

print("=======================================================Checking errors for each algorithms=================================================================")

'''Checking all types of errors for each algorithm'''

from sklearn.metrics import mean_squared_error, mean_absolute_error

# For Decision Tree algorithm
mse = mean_squared_error(y_test, dt.predict(x_test))
print(mse)

mae = mean_absolute_error(y_test, dt.predict(x_test))
print(mae)

# For Random Forest Algorithm

mse2 = mean_squared_error(y_test, rf.predict(x_test))
print(mse2)

mae2 = mean_absolute_error(y_test, rf.predict(x_test))
print(mae2)

# For KNN Algorithm

mse3 = mean_squared_error(y_test, knn.predict(x_test))
print(mse3)

mae3 = mean_absolute_error(y_test, knn.predict(x_test))
print(mae3)


# Since error of Random forest algotrithm is very least and its accuracy is also higher without overfitting so, It works well as compared to all other algorithm

'''Predicting model'''
print(rf.predict([[1.075356, 0.128897, -0.236215, -0.256224, 0.500183, -0.737285 , 0.39148,-0.174501]]))

print(y)










