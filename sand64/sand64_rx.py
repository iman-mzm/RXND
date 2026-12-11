import numpy as np
from os import urandom
import gc

def WORD_SIZE():
    return 32

MOD_MASK = (2 ** WORD_SIZE()) - 1

def rol(x, k):
    return ((x << k) & MOD_MASK) | (x >> (WORD_SIZE() - k))

def ror(x, k):
    return (x >> k) | ((x << (WORD_SIZE() - k)) & MOD_MASK)

ROUNDS64128 = 48

def ROTL(x, shift):
    return ((x << shift) & 0xFFFFFFFF) | (x >> (32 - shift))

def G0(x):
    x = np.uint32(x)
    x ^= ((x >> 3) & (x >> 2) & np.uint32(0x11111111))
    x ^= ((x << 3) & (x << 2) & np.uint32(0x88888888))
    return x & np.uint32(0xFFFFFFFF)

def G1(x):
    x = np.uint32(x)
    x ^= ((x >> 1) & (x << 1) & np.uint32(0x44444444))
    x ^= ((x << 1) & (x >> 1) & np.uint32(0x22222222))
    return x & np.uint32(0xFFFFFFFF)

def P(x):
    return (ROTL(x & 0x0F0F0F0F, 28) | ROTL(x & 0xF0F0F0F0, 12)) & np.uint32(0xFFFFFFFF)

def SWAP(x, y):
    return y, x

def Round(Pt, Rk, CryptRound):
    x, y = np.uint32(Pt[1]), np.uint32(Pt[0])
    for r in range(CryptRound):
        y ^= P(G0(x) ^ G1(ROTL(x, 4))) ^ Rk[r]
        y &= np.uint32(0xFFFFFFFF)
        x, y = SWAP(x, y)
    return np.array([x, y], dtype=np.uint32)

def A8x3(x):
    x = np.uint32(x)
    for i in range(3):
        x = ROTL(x, 28) & np.uint32(0xFFFFFFFF)
        t = (x >> 24) & np.uint32(0xF)
        x ^= ((((t << 1) | (t >> 3)) << 28) ^ ((t << 3 & np.uint32(0xF)) << 24)) & np.uint32(0xFFFFFFFF)
    return x & np.uint32(0xFFFFFFFF)

def KeySchedule(Mk, CryptRound):
    Rk = np.zeros(CryptRound, dtype=np.uint32)
    Rk[0:4] = Mk[0:4]
    for r in range(CryptRound - 4):
        Rk[r + 4] = (A8x3(Rk[r + 3]) ^ Rk[r] ^ np.uint32(r + 1)) & np.uint32(0xFFFFFFFF)
    return Rk

def encrypt(Pt, Mk, rounds=ROUNDS64128):
    Rk = KeySchedule(Mk, rounds)
    return Round(Pt, Rk, rounds)

def decrypt(Ct, Mk, rounds=ROUNDS64128):
    Rk = KeySchedule(Mk, rounds)[::-1]
    return Round(Ct, Rk, rounds)

def convert_to_binary(arr, s_groups=1):
    X = np.zeros((4 * WORD_SIZE() * s_groups, len(arr[0])), dtype=np.uint8)
    for i in range(4 * WORD_SIZE() * s_groups):
        index = i // WORD_SIZE()
        offset = WORD_SIZE() - (i % WORD_SIZE()) - 1
        X[i] = (arr[index] >> offset) & 1
    X = X.transpose()
    return X

def make_train_data(n, rounds, rot=(1, 0), a=(0x40, 0x0), b=(0x800000000, 0x0), s_groups=1):
    Y = np.frombuffer(urandom(n), dtype=np.uint8) & 1
    key = np.frombuffer(urandom(16 * n), dtype=np.uint32).reshape(4, n)

    key0 = np.array([rol(key[0], rot[0]), rol(key[1], rot[0]), rol(key[2], rot[0]), rol(key[3], rot[0]) ^ a[0]], dtype=np.uint32)
    key1 = np.array([rol(key[0], rot[1]), rol(key[1], rot[1]), rol(key[2], rot[1]), rol(key[3], rot[1]) ^ b[1]], dtype=np.uint32)

    X = []

    for i in range(s_groups):
        plain1_1 = np.copy(np.frombuffer(urandom(4 * n), dtype=np.uint32))
        plain1_2 = np.copy(np.frombuffer(urandom(4 * n), dtype=np.uint32))

        plain2_1 = np.copy(plain1_1)
        plain2_2 = np.copy(plain1_2)
        
        plain2_1[Y == 0] = rol(plain1_1[Y == 0], rot[0]) ^ a[0]
        plain2_1[Y == 1] = rol(plain1_1[Y == 1], rot[1]) ^ b[0]
        plain2_2[Y == 0] = rol(plain1_2[Y == 0], rot[0]) ^ a[1]
        plain2_2[Y == 1] = rol(plain1_2[Y == 1], rot[1]) ^ b[1]

        cipher1 = encrypt([plain1_1, plain1_2], key[:, 0], rounds)
        
        cipher2 = np.copy(cipher1)
        cipher2[:, Y == 0] = encrypt([plain2_1[Y == 0], plain2_2[Y == 0]], key0[:, 0], rounds)
        cipher2[:, Y == 1] = encrypt([plain2_1[Y == 1], plain2_2[Y == 1]], key1[:, 0], rounds)

        dl12 = np.copy(cipher1[0])
        dl12[Y == 0] ^= ror(cipher2[0, Y == 0], rot[0])
        dl12[Y == 1] ^= ror(cipher2[0, Y == 1], rot[1])

        dr12 = np.copy(cipher1[1])
        dr12[Y == 0] ^= ror(cipher2[1, Y == 0], rot[0])
        dr12[Y == 1] ^= ror(cipher2[1, Y == 1], rot[1])

        R1 = P(G0(cipher1[1]) ^ G1(ROTL(cipher1[1], 4))) ^ cipher1[0]
        R2 = np.copy(R1)
        R2[Y == 0] = P(G0(ror(cipher2[1, Y == 0], rot[0])) ^ G1(ROTL(ror(cipher2[1, Y == 0], rot[0]), 4))) ^ ror(cipher2[0, Y == 0], rot[0])
        R2[Y == 1] = P(G0(ror(cipher2[1, Y == 1], rot[1])) ^ G1(ROTL(ror(cipher2[1, Y == 1], rot[1]), 4))) ^ ror(cipher2[0, Y == 1], rot[1])

        RR1 = cipher1[1] ^ P(G0(R1) ^ G1(ROTL(R1, 4)))
        RR2 = np.copy(RR1)
        RR2[Y == 0] = ror(cipher2[1, Y == 0], rot[0]) ^ P(G0(R2[Y == 0]) ^ G1(ROTL(R2[Y == 0], 4)))
        RR2[Y == 1] = ror(cipher2[1, Y == 1], rot[1]) ^ P(G0(R2[Y == 1]) ^ G1(ROTL(R2[Y == 1], 4)))

        X.append(dl12)
        X.append(dr12)
        X.append(R1^R2)
        X.append(RR1^RR2)
        
        del plain1_1,plain1_2,plain2_1,plain2_2,cipher1,cipher2,dr12,dl12,R1,R2,RR1,RR2
        gc.collect()

    XT = convert_to_binary(X, s_groups=s_groups)
    del key,key0,key1,X;gc.collect()
    return XT, Y

def testvector():
    Pt = [0x4F5F6F7F, 0x0F1F2F3F]
    Mk = [0xCFDFEFFF, 0x8F9FAFBF, 0x4F5F6F7F, 0x0F1F2F3F]
    print(f"Plaintext: 0x{Pt[1]:08X} 0x{Pt[0]:08X}")
    print(f"Master Key: 0x{Mk[3]:08X} 0x{Mk[2]:08X} 0x{Mk[1]:08X} 0x{Mk[0]:08X}")

    # Process Encryption
    print("Process Encryption")
    Ct = encrypt(Pt, Mk)
    print(f"Ciphertext: 0x{Ct[1]:08X} 0x{Ct[0]:08X}")

    # Process Decryption
    print("Process Decryption")
    DecPt = decrypt(Ct, Mk)
    print(f"Decrypted Plaintext: 0x{DecPt[1]:08X} 0x{DecPt[0]:08X}")

    assert DecPt[0] == Pt[0] and DecPt[1] == Pt[1], "Decryption failed!"
    print("Test Passed: Decrypted plaintext matches the original plaintext.")
    
testvector()

