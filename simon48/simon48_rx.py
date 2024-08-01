import numpy as np
from os import urandom

def WORD_SIZE():
    return(24)

MASK_VAL = 2 ** WORD_SIZE() - 1

const = [0xfffffd, 0xfffffc, 0xfffffc, 0xfffffc, 0xfffffd, 0xfffffd, 0xfffffd, 0xfffffc, 0xfffffd, 0xfffffd, 0xfffffd, 0xfffffd, 0xfffffd, 0xfffffc, 0xfffffc, 0xfffffd, 0xfffffc, 0xfffffc, 0xfffffd, 0xfffffd, 0xfffffc, 0xfffffc, 0xfffffc, 0xfffffc, 0xfffffd, 0xfffffc, 0xfffffd, 0xfffffd, 0xfffffc, 0xfffffd, 0xfffffc, 0xfffffd]

def rol(x,k):
    return(((x << k) & MASK_VAL) | (x >> (WORD_SIZE() - k))) 

def ror(x,k):
    return((x >> k) | ((x << (WORD_SIZE() - k)) & MASK_VAL)) 


def enc_one_round_simon(p, k):
    c1 = p[0] 
    c0 = (rol(p[0], 8) & rol(p[0],1)) ^ rol(p[0],2) ^ p[1] ^ k
    return(c0,c1)

def dec_one_round_simon(c, k):
    c0, c1 = c[0], c[1]
    c0 = ((c0 ^ k[0]) ^ rol(c1, 2)) ^ (rol(c1, 1) & rol(c1, 8))
    return c1, c0


def expand_key_simon_reversed(k, t):
    if t < 4:
        res = []
        for i in range(t):
            res.append(k[i])
        return list(reversed(res))
    
    ks = [0 for i in range(t)]
    ks[0] = k[0]
    ks[1] = k[1]
    ks[2] = k[2]
    ks[3] = k[3]
    # print(ks)
    for i in range(t - 4):
        tmp = ror(ks[i+1],3) ^ ks[i+3]
        # print(i,t-5-i)
        ks[i+4] = const[t-5-i] ^ ks[i] ^ tmp ^ ror(tmp,1)
    return list(reversed(ks))


def expand_key_simon(k, t):
    if t < 4:
        res = []
        for i in range(t):
            res.append(k[3-i])
        return res
    # print(k,t)
    ks = [0 for i in range(t)]
    ks[0] = k[3]
    ks[1] = k[2]
    ks[2] = k[1]
    ks[3] = k[0]
    for i in range(t - 4):
        tmp = ror(ks[i+3],3) ^ ks[i+1]
        ks[i+4] = const[i] ^ ks[i] ^ tmp ^ ror(tmp,1)
        # print(i,t)
    return(ks)


def expand_key_simon_all(k, t):
    keys = [k]
    if t < 4:
        res = []
        for i in range(t):
            res.append(k[3-i])
        return res
    ks = [0 for i in range(t)]
    ks[0] = k[3]
    ks[1] = k[2]
    ks[2] = k[1]
    ks[3] = k[0]
    for i in range(t - 4):
        tmp = ror(ks[i+3],3) ^ ks[i+1]
        ks[i+4] = const[i] ^ ks[i] ^ tmp ^ ror(tmp,1)
    return(ks)

def decrypt_simon(p, ks):
    x, y = p[0], p[1]
    for k in ks:
        x,y = enc_one_round_simon((x,y), k)
    return(x, y)


def encrypt_simon(p, ks):
    x, y = p[0], p[1]
    for k in ks:
        x,y = enc_one_round_simon((x,y), k)
    return(x, y)


def decrypt_simon(c, ks):
    x, y = c[0], c[1]
    for k in reversed(ks):
        x,y = dec_one_round_simon((x,y), k)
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
    cipher = (0x6e06a5,0xacf156)
    keys = np.array([[0x1a1918],[0x121110],[0x0a0908],[0x020100]])
    ks = expand_key_simon(keys, nr)
    c0 = encrypt_simon(plain,ks)
    assert np.all(c0 == cipher)
    p0 = decrypt_simon(cipher,ks)
    assert np.all(p0 == plain)   
    keys_reversed = np.array([[3304247],[3669850],[13727783],[14638791]])
    ks_new = expand_key_simon_reversed(keys_reversed,nr)
    assert np.all(ks_new == ks)
                      
test_vector()

def make_train_data(n, nr, rot=(1, 0), a=(0x0,0x6), b=(0x0,0x10000), s_groups=1): 
   
    Y = np.frombuffer(urandom(n), dtype=np.uint8)
    Y = Y & 1
    num_rand_samples = np.sum(Y==0)

    key = np.frombuffer(urandom(16 * n), dtype=np.uint32).reshape(4, -1) & MASK_VAL
    key0 = np.array([rol(key[0], rot[0]), rol(key[1], rot[0]), rol(key[2], rot[0]), rol(key[3], rot[0]) ^ a[1]], dtype=np.uint32)
    key1 = np.array([rol(key[0], rot[1]), rol(key[1], rot[1]), rol(key[2], rot[1]), rol(key[3], rot[1]) ^ b[1]], dtype=np.uint32)

    keys = expand_key_simon(key, nr)
    keys0 = expand_key_simon(key0, nr)
    keys1 = expand_key_simon(key1, nr)

    X = []
    
    for i in range(s_groups):

        plain1_1 = np.frombuffer(urandom(4 * n), dtype=np.uint32) & MASK_VAL
        plain1_2 = np.frombuffer(urandom(4 * n), dtype=np.uint32) & MASK_VAL

        plain2_1 = np.where(Y == 0, rol(plain1_1, rot[0]) ^ a[0], rol(plain1_1, rot[1]) ^ b[0])
        plain2_2 = np.where(Y == 0, rol(plain1_2, rot[0]) ^ a[1], rol(plain1_2, rot[1]) ^ b[1])

        cipher1_1, cipher1_2 = encrypt_simon((plain1_1, plain1_2), keys)
        cipher2_1, cipher2_2 = np.where(Y == 0, encrypt_simon((plain2_1, plain2_2), keys0),
                                        encrypt_simon((plain2_1, plain2_2), keys1))
    
        dl12 = np.where(Y == 0, cipher1_1 ^ ror(cipher2_1,rot[0]), cipher1_1 ^ ror(cipher2_1,rot[1]))
        dr12 = np.where(Y == 0, cipher1_2 ^ ror(cipher2_2,rot[0]), cipher1_2 ^ ror(cipher2_2,rot[1]))
    
    
        R1 = rol(cipher1_2,8)&rol(cipher1_2,1)^rol(cipher1_2,2)^cipher1_1
        R2 = np.where(Y == 0, rol(ror(cipher2_2,rot[0]),8)&rol(ror(cipher2_2,rot[0]),1)^rol(ror(cipher2_2,rot[0]),2)^ror(cipher2_1,rot[0]),
                      rol(ror(cipher2_2,rot[1]),8)&rol(ror(cipher2_2,rot[1]),1)^rol(ror(cipher2_2,rot[1]),2)^ror(cipher2_1,rot[1]))
    
        RR1 = cipher1_2 ^ rol(R1,8) & rol(R1,1) ^ rol(R1,2)
        RR2 = np.where(Y == 0, ror(cipher2_2,rot[0]) ^ rol(R2,8) & rol(R2,1) ^ rol(R2,2),
                       ror(cipher2_2,rot[1]) ^ rol(R2,8) & rol(R2,1) ^ rol(R2,2))

        X.append(dl12)
        X.append(dr12)
        X.append(R1 ^ R2)
        X.append(RR1 ^ RR2)


    XT = convert_to_binary(X,s_groups=s_groups)

    return XT, Y


#X, Y = make_train_data(10,10,s_groups=2)

