import numpy as np
from os import urandom

def WORD_SIZE():
    return(24)

MASK_VAL = 2 ** WORD_SIZE() - 1


const_simeck = [0xfffffd, 0xfffffd, 0xfffffd, 0xfffffd, 0xfffffd, 0xfffffc, 0xfffffc, 0xfffffc, 0xfffffd, 0xfffffd, 0xfffffc, 0xfffffd, 0xfffffd, 0xfffffd, 0xfffffc, 0xfffffd, 0xfffffc, 0xfffffd, 0xfffffc, 0xfffffc, 0xfffffc, 0xfffffc, 0xfffffd, 0xfffffc, 0xfffffc, 0xfffffd, 0xfffffc, 0xfffffd, 0xfffffd, 0xfffffc, 0xfffffc, 0xfffffd, 0xfffffd, 0xfffffd, 0xfffffd, 0xfffffd]


def rol(x,k):
    return(((x << k) & MASK_VAL) | (x >> (WORD_SIZE() - k))) 
  
def ror(x,k):
    return((x >> k) | ((x << (WORD_SIZE() - k)) & MASK_VAL)) 

def enc_one_round_simeck(p, k):
    c1 = p[0] 
    c0 = (rol(p[0], 5) & rol(p[0],0)) ^ rol(p[0],1) ^ p[1] ^ k
    return(c0,c1)


def expand_key_simeck(k, t):
    ks = [0 for i in range(t)]
    ks_tmp = [0,0,0,0]
    ks_tmp[0] = k[3]
    ks_tmp[1] = k[2]
    ks_tmp[2] = k[1]
    ks_tmp[3] = k[0]
    ks[0] = ks_tmp[0]
    for i in range(1, t):
        ks[i] = ks_tmp[1]
        tmp = (rol(ks_tmp[1], 5) & rol(ks_tmp[1], 0)) ^ rol(ks_tmp[1], 1) ^ ks[i-1] ^ const_simeck[i-1]
        ks_tmp[1] = ks_tmp[2]
        ks_tmp[2] = ks_tmp[3]
        ks_tmp[3] = tmp
    return(ks)


def encrypt_simeck(p, ks):
    x, y = p[0], p[1]
    for k in ks:
        x,y = enc_one_round_simeck((x,y), k)
    return(x, y)


def convert_to_binary(arr,s_groups=1):
  X = np.zeros((4 * WORD_SIZE() * s_groups,len(arr[0])),dtype=np.uint8) 
  for i in range(4 * WORD_SIZE() * s_groups):
    index = i // WORD_SIZE() 
    offset = WORD_SIZE() - (i % WORD_SIZE()) - 1
    X[i] = (arr[index] >> offset) & 1
  X = X.transpose() 
  return(X)

def test_vector():
    nr = 36
    plain = (0x726963,0x20646e)
    cipher = (0xf3cf25,0xe33b36)
    keys = np.array([[0x1a1918],[0x121110],[0x0a0908],[0x020100]])
    ks = expand_key_simeck(keys, nr)
    c0 = encrypt_simeck(plain,ks)
    assert np.all(c0 == cipher)

test_vector()


def make_train_data(n, rounds, rot=(1, 0), a=(0x0,0x2), b=(0x0,0x40), s_groups=1):

    Y = np.frombuffer(urandom(n), dtype=np.uint8)
    Y = Y & 1
    num_rand_samples = np.sum(Y==0)

    key = np.frombuffer(urandom(16 * n), dtype=np.uint32).reshape(4, -1) & MASK_VAL
    key0 = np.array([rol(key[0], rot[0])^ 0x0000, rol(key[1], rot[0])^ 0x0000, rol(key[2], rot[0]), rol(key[3], rot[0]) ^ a[1]], dtype=np.uint32)
    key1 = np.array([rol(key[0], rot[1])^ 0x0000, rol(key[1], rot[1])^ 0x0000, rol(key[2], rot[1]), rol(key[3], rot[1]) ^ b[1]], dtype=np.uint32)

    keys = expand_key_simeck(key, rounds)
    keys0 = expand_key_simeck(key0, rounds)
    keys1 = expand_key_simeck(key1, rounds)

    X = []
    
    for i in range(s_groups):

        plain1_1 = np.frombuffer(urandom(4 * n), dtype=np.uint32) & MASK_VAL
        plain1_2 = np.frombuffer(urandom(4 * n), dtype=np.uint32) & MASK_VAL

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

#X, Y = make_train_data(10,10,s_groups=2)
