# **RXND: Rotational-XOR Neural Distinguisher for Cryptanalysis of AND-RX Block Ciphers**

This repository contains the code and results for the research on RXND, a novel neural distinguisher designed to enhance the cryptanalysis of AND-RX block ciphers such as SIMON and SIMECK. The project leverages deep learning techniques and innovative data generation methods to improve the accuracy and efficiency of distinguishing ciphertexts.

Key Features:
- Implementation of RX Neural Distinguisher (RXND) for AND-RX block ciphers.
- Novel data generation method based on multiple RX input differences.
- Optimal selection logic for RX translations and rotational offset parameters.
- Experimental results demonstrating improved accuracy and round coverage.
- Support for both SIMON32/64 and SIMECK32/64 ciphers, with scalability to larger variants.
- New support for SIMON48/96 and SIMECK48/96 ciphers.

Explore the code, datasets, and detailed analysis in this repository to understand the advancements in neural cryptanalysis presented in our research.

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
    Change the directory to the folder of the desired cipher. For example, for `simeck32`:
    ```bash
    cd RXND/simeck32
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

## Directory Structure
- `simeck32/` : Contains scripts and data related to the `SIMECK32` cipher.
- `simeck48/` : Contains scripts and data related to the `SIMECK48` cipher.
- `simeck64/` : Contains scripts and data related to the `SIMECK64` cipher.
- `simon32/`  : Contains scripts and data related to the `SIMON32` cipher.
- `simon48/`  : Contains scripts and data related to the `SIMON48` cipher.
- `simon64/`  : Contains scripts and data related to the `SIMON64` cipher.

## Additional Information
- The source code for the comparisons and further details on the experiments can be found in the respective directories. For instance, the code used for comparisons in the SIMECK32/64 cipher can be found in the `simeck32/` directory in this repository.

Explore the repository to understand the significant advancements and contributions made in the field of neural cryptanalysis through our research.
