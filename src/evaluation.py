from sklearn.metrics import mean_squared_error, r2_score

def evaluation_model(model, X_test, y_test):
    predictions = model.predict(X_test)
    mse = mean_squared_error(y_test,    predictions)
    rmse = mse ** 0.5
    r2 = r2_score(y_test, predictions)
    
    return rmse, r2 