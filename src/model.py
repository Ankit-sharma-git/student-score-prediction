from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline

def train_linear_model(df, target_column):
    X = df.drop(target_column, axis=1)
    y = df[target_column]
    
    X_train, X_test, y_train, y_test = train_test_split(
       X,y , test_size=0.2, random_state=42 
    )
    
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    return model, X_test, y_test
 
 
def train_polynomial_model(df, target_column, degree=2):
   X = df.drop(target_column, axis =1)
   y = df[target_column]
   
   X_train, X_test, y_train, y_test = train_test_split(
      X,y,test_size=0.2, random_state=42
   )
   
   model = Pipeline([
      ("poly_features", PolynomialFeatures(degree=degree)),
      ("linear_regression", LinearRegression())
   ])
   
   model.fit(X_train, y_train)
    
    
   return model , X_test, y_test