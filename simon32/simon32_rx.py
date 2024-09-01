import numpy as np
from os import urandom
import gc

def WORD_SIZE():
    return(16)

MASK_VAL = 2 ** WORD_SIZE() - 1

const = [0xfffd, 0xfffd, 0xfffd, 0xfffd,
         0xfffd, 0xfffc, 0xfffd, 0xfffc,
         0xfffc, 0xfffc, 0xfffd, 0xfffc,
         0xfffc, 0xfffd, 0xfffc, 0xfffd,
         0xfffc, 0xfffd, 0xfffd, 0xfffc,
         0xfffc, 0xfffc, 0xfffc, 0xfffd,
         0xfffd, 0xfffd, 0xfffc, 0xfffc]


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
    c0 = ((c0 ^ k) ^ rol(c1, 2)) ^ (rol(c1, 1) & rol(c1, 8))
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
        ks[i+4] = const[32-5-i] ^ ks[i] ^ tmp ^ ror(tmp,1)
    return list(reversed(ks))


def expand_key_simon(k, t):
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


def make_train_data(n, nr, rot=(1, 0), a=(0x0,0x6), b=(0x0,0x1002), s_groups=1): 
   
    Y = np.frombuffer(urandom(n), dtype=np.uint8)
    Y = Y & 1
    num_rand_samples = np.sum(Y==0)

    key = np.frombuffer(urandom(8 * n), dtype=np.uint16).reshape(4, -1) 
    key0 = np.array([rol(key[0], rot[0]), rol(key[1], rot[0]), rol(key[2], rot[0]), rol(key[3], rot[0]) ^ a[1]], dtype=np.uint16)
    key1 = np.array([rol(key[0], rot[1]), rol(key[1], rot[1]), rol(key[2], rot[1]), rol(key[3], rot[1]) ^ b[1]], dtype=np.uint16)

    keys = expand_key_simon(key, nr)
    keys0 = expand_key_simon(key0, nr)
    keys1 = expand_key_simon(key1, nr)

    X = []
    
    for i in range(s_groups):

        plain1_1 = np.frombuffer(urandom(2 * n), dtype=np.uint16)
        plain1_2 = np.frombuffer(urandom(2 * n), dtype=np.uint16)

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
    
    
def make_test_data(n, rounds, rot=(1, 0), a=(0x0,0x6), b=(0x0,0x1002), s_groups=8): 

    Y = np.frombuffer(urandom(n), dtype=np.uint8)
    Y = Y & 1
    num_rand_samples = np.sum(Y==0)

    key = np.frombuffer(urandom(8), dtype=np.uint16) 
    key0 = np.array([rol(key[0], rot[0]), rol(key[1], rot[0]), rol(key[2], rot[0]), rol(key[3], rot[0]) ^ a[1]], dtype=np.uint16)
    key1 = np.array([rol(key[0], rot[1]), rol(key[1], rot[1]), rol(key[2], rot[1]), rol(key[3], rot[1]) ^ b[1]], dtype=np.uint16)

    keys = expand_key_simon(key, rounds)
    keys0 = expand_key_simon(key0, rounds)
    keys1 = expand_key_simon(key1, rounds)
    
    #print(keys, keys0, keys1)

    X = []
    
    for i in range(s_groups):

        plain1_1 = np.frombuffer(urandom(2 * n), dtype=np.uint16)
        plain1_2 = np.frombuffer(urandom(2 * n), dtype=np.uint16)

        plain2_1 = np.where(Y == 0, rol(plain1_1, rot[0]) ^ a[0], rol(plain1_1, rot[1]) ^ b[0])
        plain2_2 = np.where(Y == 0, rol(plain1_2, rot[0]) ^ a[1], rol(plain1_2, rot[1]) ^ b[1])


        cipher1_1, cipher1_2 = encrypt_simon((plain1_1, plain1_2), keys)
        cipher2_1, cipher2_2 = np.where(Y == 0, encrypt_simon((plain2_1, plain2_2), keys0),
                                        encrypt_simon((plain2_1, plain2_2), keys1))

        cipher1_1r, cipher1_2r = dec_one_round_simon((cipher1_1, cipher1_2), keys[-1])
        cipher2_1r, cipher2_2r = np.where(Y == 0, dec_one_round_simon((cipher2_1, cipher2_2), keys0[-1]),
                                        dec_one_round_simon((cipher2_1, cipher2_2), keys1[-1]))
                                        
        dl12 = np.where(Y == 0, cipher1_1r ^ ror(cipher2_1r,rot[0]), cipher1_1r ^ ror(cipher2_1r,rot[1]))
        dr12 = np.where(Y == 0, cipher1_2r ^ ror(cipher2_2r,rot[0]), cipher1_2r ^ ror(cipher2_2r,rot[1]))
    
    
        R1 = rol(cipher1_2r,8)&rol(cipher1_2r,1)^rol(cipher1_2r,2)^cipher1_1r
        R2 = np.where(Y == 0, rol(ror(cipher2_2r,rot[0]),8)&rol(ror(cipher2_2r,rot[0]),1)^rol(ror(cipher2_2r,rot[0]),2)^ror(cipher2_1r,rot[0]),
                      rol(ror(cipher2_2r,rot[1]),8)&rol(ror(cipher2_2r,rot[1]),1)^rol(ror(cipher2_2r,rot[1]),2)^ror(cipher2_1r,rot[1]))
    
        RR1 = cipher1_2r ^ rol(R1,8) & rol(R1,1) ^ rol(R1,2)
        RR2 = np.where(Y == 0, ror(cipher2_2r,rot[0]) ^ rol(R2,8) & rol(R2,1) ^ rol(R2,2),
                       ror(cipher2_2r,rot[1]) ^ rol(R2,8) & rol(R2,1) ^ rol(R2,2))

        X.append(dl12)
        X.append(dr12)
        X.append(R1^R2)
        X.append(RR1^RR2)


    XT = convert_to_binary(X,s_groups=s_groups)

    return XT, Y

def make_randomkey_data(n, rounds, rot=(1, 0), a=(0x0,0x6), b=(0x0,0x1002), s_groups=8): 

    Y = np.frombuffer(urandom(n), dtype=np.uint8)
    Y = Y & 1
    num_rand_samples = np.sum(Y==0)

    key = np.frombuffer(urandom(8), dtype=np.uint16) 
    key0 = np.array([rol(key[0], rot[0]), rol(key[1], rot[0]), rol(key[2], rot[0]), rol(key[3], rot[0]) ^ a[1]], dtype=np.uint16)
    key1 = np.array([rol(key[0], rot[1]), rol(key[1], rot[1]), rol(key[2], rot[1]), rol(key[3], rot[1]) ^ b[1]], dtype=np.uint16)

    keys = expand_key_simon(key, rounds)
    keys0 = expand_key_simon(key0, rounds)
    keys1 = expand_key_simon(key1, rounds)
    
    wkey = np.frombuffer(urandom(8), dtype=np.uint16) 
    wkey0 = np.array([rol(wkey[0], rot[0]), rol(wkey[1], rot[0]), rol(wkey[2], rot[0]), rol(wkey[3], rot[0]) ^ a[1]], dtype=np.uint16)
    wkey1 = np.array([rol(wkey[0], rot[1]), rol(wkey[1], rot[1]), rol(wkey[2], rot[1]), rol(wkey[3], rot[1]) ^ b[1]], dtype=np.uint16)

    wkeys = expand_key_simon(wkey, rounds)
    wkeys0 = expand_key_simon(wkey0, rounds)
    wkeys1 = expand_key_simon(wkey1, rounds)
    #print(keys, keys0, keys1)

    X = []
    
    for i in range(s_groups):

        plain1_1 = np.frombuffer(urandom(2 * n), dtype=np.uint16)
        plain1_2 = np.frombuffer(urandom(2 * n), dtype=np.uint16)

        plain2_1 = np.where(Y == 0, rol(plain1_1, rot[0]) ^ a[0], rol(plain1_1, rot[1]) ^ b[0])
        plain2_2 = np.where(Y == 0, rol(plain1_2, rot[0]) ^ a[1], rol(plain1_2, rot[1]) ^ b[1])


        cipher1_1, cipher1_2 = encrypt_simon((plain1_1, plain1_2), keys)
        cipher2_1, cipher2_2 = np.where(Y == 0, encrypt_simon((plain2_1, plain2_2), keys0),
                                        encrypt_simon((plain2_1, plain2_2), keys1))

        cipher1_1r, cipher1_2r = dec_one_round_simon((cipher1_1, cipher1_2), wkeys[-1])
        cipher2_1r, cipher2_2r = np.where(Y == 0, dec_one_round_simon((cipher2_1, cipher2_2), wkeys0[-1]),
                                        dec_one_round_simon((cipher2_1, cipher2_2), wkeys1[-1]))
                                        
        dl12 = np.where(Y == 0, cipher1_1r ^ ror(cipher2_1r,rot[0]), cipher1_1r ^ ror(cipher2_1r,rot[1]))
        dr12 = np.where(Y == 0, cipher1_2r ^ ror(cipher2_2r,rot[0]), cipher1_2r ^ ror(cipher2_2r,rot[1]))
    
    
        R1 = rol(cipher1_2r,8)&rol(cipher1_2r,1)^rol(cipher1_2r,2)^cipher1_1r
        R2 = np.where(Y == 0, rol(ror(cipher2_2r,rot[0]),8)&rol(ror(cipher2_2r,rot[0]),1)^rol(ror(cipher2_2r,rot[0]),2)^ror(cipher2_1r,rot[0]),
                      rol(ror(cipher2_2r,rot[1]),8)&rol(ror(cipher2_2r,rot[1]),1)^rol(ror(cipher2_2r,rot[1]),2)^ror(cipher2_1r,rot[1]))
    
        RR1 = cipher1_2r ^ rol(R1,8) & rol(R1,1) ^ rol(R1,2)
        RR2 = np.where(Y == 0, ror(cipher2_2r,rot[0]) ^ rol(R2,8) & rol(R2,1) ^ rol(R2,2),
                       ror(cipher2_2r,rot[1]) ^ rol(R2,8) & rol(R2,1) ^ rol(R2,2))

        X.append(dl12)
        X.append(dr12)
        X.append(R1^R2)
        X.append(RR1^RR2)


    XT = convert_to_binary(X,s_groups=s_groups)

    return XT, Y


#X, Y = make_train_data(10,10,s_groups=1)

