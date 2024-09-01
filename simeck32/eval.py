import simeck32_rx as sp
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt
import gc

def evaluate_model():
    # Load the trained model
    model_path = './freshly_trained_nets/best15depth5.h5'
    model = load_model(model_path)

    # Test parameters
    round_number = 16  
    test_samples = 10**6 * 2  
    s_groups = 8  
    num_trials = 100  # تعداد تکرار برای 100 کلید صحیح مختلف
    batch_size = 30000  # تعداد نمونه‌هایی که در هر مرحله به مدل داده می‌شود

    # Variable to store accuracy for each key
    accuracies = []

    # Loop for 100 correct keys
    for i in range(num_trials):
        print(f"Evaluating with correct key {i+1}/{num_trials}")

        # Generate test data with a new correct key
        X_test, Y_test = sp.make_test_data(test_samples, round_number, s_groups=s_groups)

        # Evaluate the model with the new correct key using batch_size
        results = model.evaluate(X_test, Y_test, batch_size=batch_size, verbose=1)
        accuracies.append(results[1])  # Save the accuracy

        # Clear session and collect garbage to free GPU memory
        tf.keras.backend.clear_session()  # Clear Keras session and free memory
        gc.collect()  # Collect garbage

    # Plotting the accuracies for correct keys
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, num_trials + 1), accuracies, marker='o', linestyle='-', color='blue')

    # Add labels and title indicating this is for correct keys
    plt.title('Model Accuracy for 100 Different Correct Keys', fontsize=16)
    plt.xlabel('Key Index', fontsize=14)
    plt.ylabel('Accuracy', fontsize=14)
    
    # Grid and display
    plt.ylim(0.4, 1)
    plt.grid(True)

    # Save the figure with high resolution for the paper
    plt.savefig("correct_key_accuracy_comparison.png", dpi=300, bbox_inches='tight')

    # Show the plot
    plt.show()

if __name__ == '__main__':
    evaluate_model()

