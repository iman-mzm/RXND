import simeck48_rx as sp
import numpy as np
from tensorflow.keras.models import load_model


def evaluate_model():
    # Load the trained model
    model_path = './freshly_trained_nets/best19depth5.h5'
    model = load_model(model_path)

    # Generate test data
    round_number = 19  
    test_samples = 10**6 * 2  
    s_groups = 8  

    
    X_test, Y_test = sp.make_train_data(test_samples, round_number, s_groups=s_groups)

    # Evaluate the model
    results = model.evaluate(X_test, Y_test, verbose=1)
    print(f"Test Loss: {results[0]}")
    print(f"Test Accuracy: {results[1]}")
    print(f"True Positives: {results[2]}")
    print(f"True Negatives: {results[3]}")
    print(f"False Positives: {results[4]}")
    print(f"False Negatives: {results[5]}")

if __name__ == '__main__':
    evaluate_model()
