import numpy as np
from os import urandom


def WORD_SIZE():
    return(32)

MASK_VAL = 2 ** WORD_SIZE() - 1
CONSTANT = 2**WORD_SIZE() - 4


def get_sequence(num_rounds):
    if num_rounds < 40:
        states = [1] * 5
    else:
        states = [1] * 6
    for i in range(num_rounds - 5):
        if num_rounds < 40:
            feedback = states[i + 2] ^ states[i]
        else:
            feedback = states[i + 1] ^ states[i]
        states.append(feedback)
    return tuple(states)


def rol(x, k):
    return(((x << k) & MASK_VAL) | (x >> (WORD_SIZE() - k)))
def ror(x, k):
    return((x >> k) | ((x << (WORD_SIZE() - k)) & MASK_VAL))

def enc_one_round(p, k):
    c1 = p[0] 
    c0 = (rol(p[0], 5) & rol(p[0],0)) ^ rol(p[0],1) ^ p[1] ^ k
    return(c0,c1)


def expand_keys(k, t):
    sequence = get_sequence(t)
    ks = [0 for i in range(t)];
    #ks[0] = k[len(k)-1];
    states = list(reversed(k[:len(k)]));
    for i in range(t):
        ks[i] = states[0]
        l, r = states[1], states[0]
        l, r = enc_one_round((l, r), CONSTANT^sequence[i]);

        states.append(l)
        states.pop(0)
        states[0] = r
    return(ks);

def encrypt_simeck(p, ks):
    x, y = p[0], p[1]
    for k in ks:
        x,y = enc_one_round((x,y), k)
    return(x, y)

def check_testvector():
    key = (0x1b1a1918,0x13121110,0x0b0a0908,0x03020100)
    pt = (0x656b696c, 0x20646e75)
    ks = expand_keys(key, 44)
    ct = encrypt_simeck(pt, ks)
    if (ct == (0x45ce6902, 0x5f7ab7ed)):
        print("Testvector verified.")
        return True
    else:
        print(f"Testvector not verified: {ct}")
        return False

#check_testvector()

def convert_to_binary(arr,s_groups=1):
  X = np.zeros((4 * WORD_SIZE() * s_groups,len(arr[0])),dtype=np.uint8) 
  for i in range(4 * WORD_SIZE() * s_groups):
    index = i // WORD_SIZE() 
    offset = WORD_SIZE() - (i % WORD_SIZE()) - 1
    X[i] = (arr[index] >> offset) & 1
  X = X.transpose() 
  return(X)

def make_train_data(n, rounds, rot=(1, 30), a=(0x0,0x4), b=(0x0,0x2), s_groups=1):

    Y = np.frombuffer(urandom(n), dtype=np.uint8)
    Y = Y & 1
    num_rand_samples = np.sum(Y==0)

    key = np.frombuffer(urandom(16 * n), dtype=np.uint32).reshape(4, -1) 
    key0 = np.array([rol(key[0], rot[0])^ 0x0000, rol(key[1], rot[0])^ 0x0000, rol(key[2], rot[0]), rol(key[3], rot[0]) ^ a[1]], dtype=np.uint32)
    key1 = np.array([rol(key[0], rot[1])^ 0x0000, rol(key[1], rot[1])^ 0x0000, rol(key[2], rot[1]), rol(key[3], rot[1]) ^ b[1]], dtype=np.uint32)

    keys = expand_keys(key, rounds)
    keys0 = expand_keys(key0, rounds)
    keys1 = expand_keys(key1, rounds)

    X = []
    
    for i in range(s_groups):

        plain1_1 = np.frombuffer(urandom(4 * n), dtype=np.uint32)
        plain1_2 = np.frombuffer(urandom(4 * n), dtype=np.uint32)

        plain2_1 = np.where(Y == 0, rol(plain1_1, rot[0]) ^ a[0], rol(plain1_1, rot[1]) ^ b[0])
        plain2_2 = np.where(Y == 0, rol(plain1_2, rot[0]) ^ a[1], rol(plain1_2, rot[1]) ^ b[1])


        cipher1_1, cipher1_2 = encrypt_simeck((plain1_1, plain1_2), keys)
        cipher2_1, cipher2_2 = np.where(Y == 0, encrypt_simeck((plain2_1, plain2_2), keys0),
                                        encrypt_simeck((plain2_1, plain2_2), keys1))

    
        dl12 = np.where(Y == 0, cipher1_1 ^ ror(cipher2_1,rot[0]), cipher1_1 ^ ror(cipher2_1,rot[1]))
        dr12 = np.where(Y == 0, cipher1_2 ^ ror(cipher2_2,rot[0]), cipher1_2 ^ ror(cipher2_2,rot[1]))
    
        R1 = rol(cipher1_2,5)&rol(cipher1_2,0)^rol(cipher1_2,1)^cipher1_1
        R2 = np.where(Y == 0, rol(ror(cipher2_2,rot[0]),5)&rol(ror(cipher2_2,rot[0]),0)^rol(ror(cipher2_2,rot[0]),1)^ror(cipher2_1,rot[0]),
                      rol(ror(cipher2_2,rot[1]),5)&rol(ror(cipher2_2,rot[1]),0)^rol(ror(cipher2_2,rot[1]),1)^ror(cipher2_1,rot[1]))

        RR1 = cipher1_2 ^ rol(R1,5) & rol(R1,0) ^ rol(R1,1)
        RR2 = np.where(Y == 0, ror(cipher2_2,rot[0]) ^ rol(R2,5) & rol(R2,0) ^ rol(R2,1),
                       ror(cipher2_2,rot[1]) ^ rol(R2,5) & rol(R2,0) ^ rol(R2,1))

        X.append(dl12)
        X.append(dr12)
        X.append(R1 ^ R2)
        X.append(RR1 ^ RR2)


    XT = convert_to_binary(X, s_groups=s_groups)
    return XT, Y

#X, Y = make_train_data(10,10,s_groups=1)