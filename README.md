# **RXND: Rotational-XOR Neural Distinguisher for Cryptanalysis of SIMON-Like Block Ciphers**

This repository contains the code and results for the research on RXND, a novel neural distinguisher designed to enhance the cryptanalysis of SIMON-Like block ciphers such as SIMON and SIMECK. The project leverages deep learning techniques and innovative data generation methods to improve the accuracy and efficiency of distinguishing ciphertexts.

Key Features:
- Implementation of RX Neural Distinguisher (RXND) for SIMON-Like block ciphers.
- Novel data generation method based on multiple RX input differences.
- Optimal selection logic for RX translations and rotational offset parameters.
- Experimental results demonstrating improved accuracy and round coverage.
- Support for both SIMON and SIMECK ciphers, with scalability to other AND-RX ciphers.

## Prerequisites
Ensure you have the following dependencies installed:
- Python 3.x
- Tensorflow-gpu 2.x
- numpy
- matplotlib
- pandas

## Installation

1. **Clone the Repository:**
    ```bash
    git clone https://github.com/iman-mzm/RXND.git
    ```

2. **Navigate to the Desired Cipher Directory:**
    Change the directory to the folder of the desired cipher. For example, for `simon96/96`:
    ```bash
    cd RXND/simon96
    ```

## Running the Script
To start the training process for the RX distinguisher:

1. **Run the Main Script:**
    Execute the `main.py` script in the chosen cipher directory:
    ```bash
    python main.py
    ```

## Notes
- The script will initiate the training process and output the progress and results to the console.
- Ensure that you adjust any parameters in the `main.py` script to suit your specific requirements before running the script.

### Evaluating the Trained Model
After the training is complete, you can evaluate the model using the `eval.py` script.

2. **Run the Evaluation Script:**
    Execute the `eval.py` script to evaluate the trained model.
    ```bash
    python eval.py
    ```

    - The script will load the trained distinguisher and evaluate it using the specified parameters.
    - Results of the evaluation will be output to the console.
   
## Directory Structure
- `simeck32/` : Contains scripts and data related to the `SIMECK32` cipher.
- `simeck48/` : Contains scripts and data related to the `SIMECK48` cipher.
- `simeck64/` : Contains scripts and data related to the `SIMECK64` cipher.
- `simon32/`  : Contains scripts and data related to the `SIMON32` cipher.
- `simon48/`  : Contains scripts and data related to the `SIMON48/72` and `SIMON48/96` ciphers.
- `simon64/`  : Contains scripts and data related to the `SIMON64` cipher.
- `simon96/`  : Contains scripts and data related to the `SIMON96` cipher.
- `simon128/`  : Contains scripts and data related to the `SIMON128` cipher.

## Additional Information
- The source code for comparing models in terms of the number of parameters and FLOPs can be found in the `network.py` script in the `simeck32/` directory. By selecting different models in this script, you can obtain and compare their parameter counts and FLOPs.
- The `eval.py` and `test_randomkeys.py` scripts in the `simon32` and `simeck32` folders are related to key recovery tests with correct and incorrect keys, respectively.

Explore the repository to gain insights into our contributions and advancements in the field of neural cryptanalysis.
