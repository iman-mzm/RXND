import numpy as np
from os import urandom
import simeck32_rx as sp
import tensorflow as tf
from tensorflow.keras.models import load_model
import gc

def evaluate_model():
    # Load the trained model
    model_path = './freshly_trained_nets/best13depth5.h5'
    model = load_model(model_path)

    # Number of rounds, test samples and s_groups
    round_number = 14  
    test_samples = 10**6 * 2  
    s_groups = 8  
    num_wrong_keys = 100

    # Generate a fixed key for encryption
    fixed_key = np.frombuffer(urandom(8), dtype=np.uint16)

    # Variables to store cumulative results
    total_loss = 0
    total_accuracy = 0
    total_true_positives = 0
    total_true_negatives = 0
    total_false_positives = 0
    total_false_negatives = 0

    # Loop for 100 wrong keys
    for i in range(num_wrong_keys):
        print(f"Evaluating with wrong key {i+1}/{num_wrong_keys}")

        # Generate test data with wrong key (کلید نادرست تولید می‌شود)
        X_test, Y_test = sp.make_fixedkey_data(test_samples, round_number, fixed_key, s_groups=s_groups)

        # Evaluate the model with the wrong key
        results = model.evaluate(X_test, Y_test, verbose=1)
        
        # Accumulate the results
        total_loss += results[0]
        total_accuracy += results[1]
        total_true_positives += results[2]
        total_true_negatives += results[3]
        total_false_positives += results[4]
        total_false_negatives += results[5]

        # Clear session and collect garbage to free GPU memory
        tf.keras.backend.clear_session()
        gc.collect()

        # Optionally, reset GPU memory (may not be needed, but useful in some cases)
        # This might require TensorFlow to be built with specific support
        if tf.config.experimental.get_memory_info('GPU:0')['current'] > 0:
            tf.config.experimental.reset_memory_stats('GPU:0')
    
    # Compute average results
    avg_loss = total_loss / num_wrong_keys
    avg_accuracy = total_accuracy / num_wrong_keys
    avg_true_positives = total_true_positives / num_wrong_keys
    avg_true_negatives = total_true_negatives / num_wrong_keys
    avg_false_positives = total_false_positives / num_wrong_keys
    avg_false_negatives = total_false_negatives / num_wrong_keys

    # Print the average results
    print(f"Average Test Loss: {avg_loss}")
    print(f"Average Test Accuracy: {avg_accuracy}")
    print(f"Average True Positives: {avg_true_positives}")
    print(f"Average True Negatives: {avg_true_negatives}")
    print(f"Average False Positives: {avg_false_positives}")
    print(f"Average False Negatives: {avg_false_negatives}")

if __name__ == '__main__':
    evaluate_model()

