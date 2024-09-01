import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt
import gc
import simeck32_rx as sp

def evaluate():
    # Load the trained model
    model_path = './freshly_trained_nets/best14depth5.h5'
    model = load_model(model_path)

    # Number of rounds, test samples and s_groups
    round_number = 15  
    test_samples = 10**6 * 2  
    s_groups = 8  
    num_trials = 100
    batch_size = 10000  # Batch size for evaluation

    # Variables to store cumulative results and individual accuracies
    total_loss = 0
    total_accuracy = 0
    total_true_positives = 0
    total_true_negatives = 0
    total_false_positives = 0
    total_false_negatives = 0

    accuracies = []

    # Loop for 100 random key pairs
    for i in range(num_trials):
        print(f"Evaluating with random key pair {i+1}/{num_trials}")

        # Generate random keys and data for each iteration
        X_test, Y_test = sp.make_randomkey_data(test_samples, round_number, s_groups=s_groups)

        # Evaluate the model with the random key pair using batch_size
        results = model.evaluate(X_test, Y_test, batch_size=batch_size, verbose=1)
        
        # Collect the accuracy for each trial
        accuracies.append(results[1])

        # Accumulate the results
        total_loss += results[0]
        total_accuracy += results[1]
        total_true_positives += results[2]
        total_true_negatives += results[3]
        total_false_positives += results[4]
        total_false_negatives += results[5]

        # Clear session and collect garbage to free GPU memory
        tf.keras.backend.clear_session()  # Clear Keras session and free memory
        gc.collect()  # Collect garbage

    # Compute average results
    avg_loss = total_loss / num_trials
    avg_accuracy = total_accuracy / num_trials
    avg_true_positives = total_true_positives / num_trials
    avg_true_negatives = total_true_negatives / num_trials
    avg_false_positives = total_false_positives / num_trials
    avg_false_negatives = total_false_negatives / num_trials

    # Print the average results
    print(f"Average Test Loss: {avg_loss}")
    print(f"Average Test Accuracy: {avg_accuracy}")
    print(f"Average True Positives: {avg_true_positives}")
    print(f"Average True Negatives: {avg_true_negatives}")
    print(f"Average False Positives: {avg_false_positives}")
    print(f"Average False Negatives: {avg_false_negatives}")

    # Plotting the accuracies
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, num_trials + 1), accuracies, marker='o', linestyle='-', color='blue', label='Random Key Accuracy')
    
    # Plot the mean accuracy line in red
    mean_accuracy = np.mean(accuracies)
    plt.axhline(mean_accuracy, color='red', linestyle='--', linewidth=1, alpha=0.7, label=f'Mean Accuracy: {mean_accuracy:.2f}')

    # Add labels and title
    plt.title('Distinguisher Accuracy for 100 Random Keys', fontsize=16)
    plt.xlabel('Key Index', fontsize=14)
    plt.ylabel('Distinguisher Accuracy', fontsize=14)
    
    # Add a legend
    plt.legend(fontsize=12)

    # Grid and display
    plt.ylim(0.4, 1)
    plt.grid(True)
    
    # Save the figure with high resolution for the paper
    plt.savefig("wrong_key_accuracy_comparison.png", dpi=300, bbox_inches='tight')
    
    # Show the plot
    plt.show()

if __name__ == '__main__':
    evaluate()

