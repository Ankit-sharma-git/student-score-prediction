from src.data_loader import load_data
from src.preprocessing import clean_data, encode_categorical

from src.visualization import plot_correlation
from src.model import train_linear_model, train_polynomial_model

from src.evaluation import evaluation_model

DATA_PATH = 'dataset/StudentPerformanceFactors.csv'
TARGET = "Exam_Score"

def main():
    print("program started....")
    df = load_data(DATA_PATH)
    df = clean_data(df)
    df = encode_categorical(df)
    
    plot_correlation(df)
    
    print("Training Linear Regression...")
    linear_model, X_test, y_test = train_linear_model(df, TARGET)
    linear_rmse, linear_r2 = evaluation_model(linear_model, X_test, y_test )
    
    print("\nLinear Regression Results:")
    print("RMSE:", linear_rmse)
    print("R2:", linear_r2)
    
    print("\n Training Polynomial Regression...")
    poly_model, X_test, y_test = train_polynomial_model(df, TARGET, degree=2)
    poly_rmse , poly_r2 = evaluation_model(poly_model, X_test, y_test)
    
    print("\n Polynomial Regression Results:")
    print("RMSE:", poly_rmse)
    print("R2:", poly_r2)
    
if __name__ == "__main__":
    main()