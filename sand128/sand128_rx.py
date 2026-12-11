import numpy as np
from os import urandom
import gc

def WORD_SIZE():
    return 64

MOD_MASK = np.uint64((2 ** WORD_SIZE()) - 1)

def rol(x, k):
    return ((x << k) & MOD_MASK) | (x >> (WORD_SIZE() - k))

def ror(x, k):
    return ((x >> k) | ((x << (WORD_SIZE() - k)) & MOD_MASK)) & MOD_MASK

def ROTL(x, shift):
    x = x & MOD_MASK
    return ((x << shift) & MOD_MASK) | (x >> (WORD_SIZE() - shift))

def G0(x):
    x = x & MOD_MASK
    x ^= ((x >> 3) & (x >> 2) & np.uint64(0x1111111111111111))
    x ^= ((x << 3) & (x << 2) & np.uint64(0x8888888888888888))
    return x & MOD_MASK

def G1(x):
    x = x & MOD_MASK
    x ^= ((x >> 1) & (x << 1) & np.uint64(0x4444444444444444))
    x ^= ((x << 1) & (x >> 1) & np.uint64(0x2222222222222222))
    return x & MOD_MASK

def P(x):
    x = x & MOD_MASK
    return (ROTL(x & np.uint64(0x00FF00FF00FF00FF), 56) | ROTL(x & np.uint64(0xFF00FF00FF00FF00), 24)) & MOD_MASK

def SWAP(x, y):
    return y, x

def Round_vectorized(Pt, Rk, CryptRound):
    x = Pt[1] & MOD_MASK
    y = Pt[0] & MOD_MASK
    for r in range(CryptRound):
        temp = P(G0(x) ^ G1(ROTL(x, 4))) ^ Rk[r]
        y = y ^ temp
        y = y & MOD_MASK
        x, y = y, x  # SWAP
    return np.array([x, y], dtype=np.uint64)

def A16x3(x):
    x = x & MOD_MASK
    for i in range(3):
        x = ROTL(x, 60) & MOD_MASK
        t = (x >> 56) & np.uint64(0xF)
        x ^= ((( (t << 1) | (t >> 3) ) << 60 ) ^ ( ((t << 3) & np.uint64(0xF)) << 56 )) & MOD_MASK
    return x & MOD_MASK

def KeySchedule(Mk, CryptRound, Dec):
    n = Mk.shape[1]  # Number of keys
    Rk = np.zeros((CryptRound, n), dtype=np.uint64)
    Rk[0] = Mk[0]
    Rk[1] = Mk[1]
    for r in range(CryptRound - 2):
        Rk[r + 2] = (A16x3(Rk[r + 1]) ^ Rk[r] ^ np.uint64(r + 1)) & MOD_MASK
    if Dec == 1:
        Rk = Rk[::-1]
    return Rk

ROUNDS128128 = 54

def encrypt(Pt, Mk, rounds=ROUNDS128128):
    if np.ndim(Pt[0]) > 0:
        # Vectorized encryption
        Rk = KeySchedule(Mk, rounds, Dec=0)
        Ct = Round_vectorized(Pt, Rk, rounds)
    else:
        # Scalar encryption
        Rk = KeySchedule(Mk, rounds, Dec=0)
        Pt_array = np.array(Pt, dtype=np.uint64).reshape(2, 1)
        Rk_array = Rk.reshape(rounds, 1)
        Ct = Round_vectorized(Pt_array, Rk_array, rounds)
        Ct = Ct[:, 0]  # Convert back to 1D array
    return Ct

def decrypt(Ct, Mk, rounds=ROUNDS128128):
    if np.ndim(Ct[0]) > 0:
        # Vectorized decryption
        Rk = KeySchedule(Mk, rounds, Dec=1)
        Pt = Round_vectorized(Ct, Rk, rounds)
    else:
        # Scalar decryption
        Rk = KeySchedule(Mk, rounds, Dec=1)
        Ct_array = np.array(Ct, dtype=np.uint64).reshape(2, 1)
        Rk_array = Rk.reshape(rounds, 1)
        Pt = Round_vectorized(Ct_array, Rk_array, rounds)
        Pt = Pt[:, 0]  # Convert back to 1D array
    return Pt

def rotate_right(x, k):
    # x is array, k is array of 0s and 1s
    x_shifted_0 = x
    x_shifted_1 = ((x >> 1) | ((x << (WORD_SIZE() - 1)) & MOD_MASK)) & MOD_MASK
    return np.where(k == 0, x_shifted_0, x_shifted_1)

def make_train_data(n, rounds, rot=(1, 0), a=(0x40, 0x0), b=(0x800000000, 0x0), s_groups=1):
    # Generate labels
    Y = np.frombuffer(urandom(n), dtype=np.uint8) & 1
    # Generate random keys
    key_bytes = urandom(16 * n)
    key = np.frombuffer(key_bytes, dtype=np.uint64).reshape(n, 2).transpose()  # Shape: (2, n)

    # Prepare modified keys based on rotations and constants
    key0 = np.array([rol(key[0], rot[0]) & MOD_MASK, (rol(key[1], rot[0]) ^ a[0]) & MOD_MASK], dtype=np.uint64)
    key1 = np.array([rol(key[0], rot[1]) & MOD_MASK, (rol(key[1], rot[1]) ^ b[1]) & MOD_MASK], dtype=np.uint64)

    X = []

    for i in range(s_groups):
        # Generate random plaintexts
        plain1_0 = np.frombuffer(urandom(8 * n), dtype=np.uint64)
        plain1_1 = np.frombuffer(urandom(8 * n), dtype=np.uint64)

        # Modify plaintexts based on labels
        plain2_0 = np.where(Y == 0, (rol(plain1_0, rot[0]) ^ a[0]) & MOD_MASK, (plain1_0 ^ b[0]) & MOD_MASK)
        plain2_1 = np.where(Y == 0, (rol(plain1_1, rot[0]) ^ a[1]) & MOD_MASK, (plain1_1 ^ b[1]) & MOD_MASK)

        # Encrypt plaintexts with original and modified keys
        cipher1 = encrypt([plain1_0, plain1_1], key, rounds)
        cipher2 = np.copy(cipher1)

        # Encrypt with modified keys
        key_mod = np.where(Y == 0, key0, key1)
        cipher2 = encrypt([plain2_0, plain2_1], key_mod, rounds)

        # Generate rotations per sample
        rot_array = np.array(rot)
        rotations = rot_array[Y]

        # Use rotate_right function
        cipher2_0_rotated = rotate_right(cipher2[0], rotations)
        cipher2_1_rotated = rotate_right(cipher2[1], rotations)

        dl12 = cipher1[0] ^ cipher2_0_rotated
        dr12 = cipher1[1] ^ cipher2_1_rotated

        # Compute intermediate values for features
        R1 = P(G0(cipher1[1]) ^ G1(ROTL(cipher1[1], 4))) ^ cipher1[0]
        R2 = P(G0(cipher2_1_rotated) ^ G1(ROTL(cipher2_1_rotated, 4))) ^ cipher2_0_rotated

        RR1 = cipher1[1] ^ P(G0(R1) ^ G1(ROTL(R1, 4)))
        RR2 = cipher2_1_rotated ^ P(G0(R2) ^ G1(ROTL(R2, 4)))

        # Collect features
        X.append(dl12)
        X.append(dr12)
        X.append(R1 ^ R2)
        X.append(RR1 ^ RR2)

        # Clean up to save memory
        del plain1_0, plain1_1, plain2_0, plain2_1, cipher1, cipher2
        gc.collect()

    # Convert features to binary format
    X = np.concatenate(X)
    X = X.reshape(4 * s_groups, n)
    XT = convert_to_binary(X, s_groups=s_groups)
    del key, key0, key1, X
    gc.collect()
    return XT, Y

def convert_to_binary(arr, s_groups=1):
    X = np.zeros((4 * WORD_SIZE() * s_groups, arr.shape[1]), dtype=np.uint8)
    for i in range(4 * WORD_SIZE() * s_groups):
        index = i // WORD_SIZE()
        offset = WORD_SIZE() - (i % WORD_SIZE()) - 1
        X[i] = (arr[index] >> offset) & 1
    X = X.transpose()
    return X

def testvector():
    Pt = [0x7F6F5F4F3F2F1F0F, 0xFFEFDFCFBFAF9F8F]
    Mk = np.array([0x1716151413121110, 0x1F1E1D1C1B1A1918], dtype=np.uint64).reshape(2, 1)
    print(f"Plaintext: 0x{Pt[1]:016X} 0x{Pt[0]:016X}")
    print(f"Master Key: 0x{Mk[1][0]:016X} 0x{Mk[0][0]:016X}")

    # Process Encryption
    print("Process Encryption")
    Pt_array = np.array(Pt, dtype=np.uint64).reshape(2, 1)
    Ct = encrypt(Pt_array, Mk)
    print(f"Ciphertext: 0x{Ct[1][0]:016X} 0x{Ct[0][0]:016X}")

    # Process Decryption
    print("Process Decryption")
    DecPt = decrypt(Ct, Mk)
    print(f"Decrypted Plaintext: 0x{DecPt[1][0]:016X} 0x{DecPt[0][0]:016X}")

    assert DecPt[0][0] == Pt[0] and DecPt[1][0] == Pt[1], "Decryption failed!"
    print("Test Passed: Decrypted plaintext matches the original plaintext.")

# Run the test vector to verify the implementation
testvector()

# Example usage of make_train_data
if __name__ == "__main__":
    n_samples = 1000  # Adjust n_samples as needed
    rounds = 8        # Number of rounds for which to generate data
    X, Y = make_train_data(n_samples, rounds)
    print(f"Generated {len(X)} samples for training.")

