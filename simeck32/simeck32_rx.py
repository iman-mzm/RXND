import numpy as np
from os import urandom


def WORD_SIZE():
    return(16)

MASK_VAL = 2 ** WORD_SIZE() - 1



const_simeck = [0xfffd, 0xfffd, 0xfffd, 0xfffd,
                0xfffd, 0xfffc, 0xfffc, 0xfffc,
                0xfffd, 0xfffd, 0xfffc, 0xfffd,
                0xfffd, 0xfffd, 0xfffc, 0xfffd,
                0xfffc, 0xfffd, 0xfffc, 0xfffc,
                0xfffc, 0xfffc, 0xfffd, 0xfffc,
                0xfffc, 0xfffd, 0xfffc, 0xfffd,
                0xfffd, 0xfffc, 0xfffc, 0xfffd]


def rol(x,k):
    return(((x << k) & MASK_VAL) | (x >> (WORD_SIZE() - k))) 

def ror(x,k):
    return((x >> k) | ((x << (WORD_SIZE() - k)) & MASK_VAL)) 
  
def enc_one_round_simeck(p, k):
    c1 = p[0] 
    c0 = (rol(p[0], 5) & rol(p[0],0)) ^ rol(p[0],1) ^ p[1] ^ k
    return(c0,c1)

def dec_one_round_simeck(c, k):
    c0 = c[0]
    c1 = c[1] 
    p0 = c1
    p1 = (rol(c1, 5) & rol(c1,0)) ^ rol(c1,1) ^ c0 ^ k
    return(p0,p1)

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

def decrypt_simeck(c, ks):
    x, y = c[0], c[1]
    for k in reversed(ks):
        x,y = dec_one_round_simeck((x,y), k)
    return(x, y)
    
def convert_to_binary(arr,s_groups=8):
  X = np.zeros((4 * WORD_SIZE() * s_groups,len(arr[0])),dtype=np.uint8) 
  for i in range(4 * WORD_SIZE() * s_groups):
    index = i // WORD_SIZE() 
    offset = WORD_SIZE() - (i % WORD_SIZE()) - 1
    X[i] = (arr[index] >> offset) & 1
  X = X.transpose() 
  return(X)

def make_train_data(n, rounds, rot=(1, 0), a=(0x0,0x2), b=(0x0,0x40), s_groups=8): 

    Y = np.frombuffer(urandom(n), dtype=np.uint8)
    Y = Y & 1
    num_rand_samples = np.sum(Y==0)

    key = np.frombuffer(urandom(8 * n), dtype=np.uint16).reshape(4, -1) 
    key0 = np.array([rol(key[0], rot[0]), rol(key[1], rot[0]), rol(key[2], rot[0]), rol(key[3], rot[0]) ^ a[1]], dtype=np.uint16)
    key1 = np.array([rol(key[0], rot[1]), rol(key[1], rot[1]), rol(key[2], rot[1]), rol(key[3], rot[1]) ^ b[1]], dtype=np.uint16)

    keys = expand_key_simeck(key, rounds)
    keys0 = expand_key_simeck(key0, rounds)
    keys1 = expand_key_simeck(key1, rounds)

    X = []
    
    for i in range(s_groups):

        plain1_1 = np.frombuffer(urandom(2 * n), dtype=np.uint16)
        plain1_2 = np.frombuffer(urandom(2 * n), dtype=np.uint16)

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
        X.append(R1^R2)
        X.append(RR1^RR2)


    XT = convert_to_binary(X, s_groups=s_groups)
    return XT, Y

def make_test_data(n, rounds, rot=(1, 0), a=(0x0,0x2), b=(0x0,0x40), s_groups=8): 

    Y = np.frombuffer(urandom(n), dtype=np.uint8)
    Y = Y & 1
    num_rand_samples = np.sum(Y==0)

    key = np.frombuffer(urandom(8), dtype=np.uint16) 
    key0 = np.array([rol(key[0], rot[0]), rol(key[1], rot[0]), rol(key[2], rot[0]), rol(key[3], rot[0]) ^ a[1]], dtype=np.uint16)
    key1 = np.array([rol(key[0], rot[1]), rol(key[1], rot[1]), rol(key[2], rot[1]), rol(key[3], rot[1]) ^ b[1]], dtype=np.uint16)

    keys = expand_key_simeck(key, rounds)
    keys0 = expand_key_simeck(key0, rounds)
    keys1 = expand_key_simeck(key1, rounds)
    
    #print(keys, keys0, keys1)

    X = []
    
    for i in range(s_groups):

        plain1_1 = np.frombuffer(urandom(2 * n), dtype=np.uint16)
        plain1_2 = np.frombuffer(urandom(2 * n), dtype=np.uint16)

        plain2_1 = np.where(Y == 0, rol(plain1_1, rot[0]) ^ a[0], rol(plain1_1, rot[1]) ^ b[0])
        plain2_2 = np.where(Y == 0, rol(plain1_2, rot[0]) ^ a[1], rol(plain1_2, rot[1]) ^ b[1])


        cipher1_1, cipher1_2 = encrypt_simeck((plain1_1, plain1_2), keys)
        cipher2_1, cipher2_2 = np.where(Y == 0, encrypt_simeck((plain2_1, plain2_2), keys0),
                                        encrypt_simeck((plain2_1, plain2_2), keys1))

        cipher1_1r, cipher1_2r = dec_one_round_simeck((cipher1_1, cipher1_2), keys[-1])
        cipher2_1r, cipher2_2r = np.where(Y == 0, dec_one_round_simeck((cipher2_1, cipher2_2), keys0[-1]),
                                        dec_one_round_simeck((cipher2_1, cipher2_2), keys1[-1]))
                                        
        dl12 = np.where(Y == 0, cipher1_1r ^ ror(cipher2_1r,rot[0]), cipher1_1r ^ ror(cipher2_1r,rot[1]))
        dr12 = np.where(Y == 0, cipher1_2r ^ ror(cipher2_2r,rot[0]), cipher1_2r ^ ror(cipher2_2r,rot[1]))
    
        R1 = rol(cipher1_2r,5)&rol(cipher1_2r,0)^rol(cipher1_2r,1)^cipher1_1r
        R2 = np.where(Y == 0, rol(ror(cipher2_2r,rot[0]),5)&rol(ror(cipher2_2r,rot[0]),0)^rol(ror(cipher2_2r,rot[0]),1)^ror(cipher2_1r,rot[0]),
                      rol(ror(cipher2_2r,rot[1]),5)&rol(ror(cipher2_2r,rot[1]),0)^rol(ror(cipher2_2r,rot[1]),1)^ror(cipher2_1r,rot[1]))

        RR1 = cipher1_2r ^ rol(R1,5) & rol(R1,0) ^ rol(R1,1)
        RR2 = np.where(Y == 0, ror(cipher2_2r,rot[0]) ^ rol(R2,5) & rol(R2,0) ^ rol(R2,1),
                       ror(cipher2_2r,rot[1]) ^ rol(R2,5) & rol(R2,0) ^ rol(R2,1))

        X.append(dl12)
        X.append(dr12)
        X.append(R1^R2)
        X.append(RR1^RR2)


    XT = convert_to_binary(X, s_groups=s_groups)
    return XT, Y

def make_randomkey_data(n, rounds, rot=(1, 0), a=(0x0,0x2), b=(0x0,0x40), s_groups=8): 

    Y = np.frombuffer(urandom(n), dtype=np.uint8)
    Y = Y & 1
    num_rand_samples = np.sum(Y==0)

    key = np.frombuffer(urandom(8), dtype=np.uint16) 
    key0 = np.array([rol(key[0], rot[0]), rol(key[1], rot[0]), rol(key[2], rot[0]), rol(key[3], rot[0]) ^ a[1]], dtype=np.uint16)
    key1 = np.array([rol(key[0], rot[1]), rol(key[1], rot[1]), rol(key[2], rot[1]), rol(key[3], rot[1]) ^ b[1]], dtype=np.uint16)

    keys = expand_key_simeck(key, rounds)
    keys0 = expand_key_simeck(key0, rounds)
    keys1 = expand_key_simeck(key1, rounds)
    
    wkey = np.frombuffer(urandom(8), dtype=np.uint16) 
    wkey0 = np.array([rol(wkey[0], rot[0]), rol(wkey[1], rot[0]), rol(wkey[2], rot[0]), rol(wkey[3], rot[0]) ^ a[1]], dtype=np.uint16)
    wkey1 = np.array([rol(wkey[0], rot[1]), rol(wkey[1], rot[1]), rol(wkey[2], rot[1]), rol(wkey[3], rot[1]) ^ b[1]], dtype=np.uint16)

    wkeys = expand_key_simeck(wkey, rounds)
    wkeys0 = expand_key_simeck(wkey0, rounds)
    wkeys1 = expand_key_simeck(wkey1, rounds)
    #print(keys, keys0, keys1)

    X = []
    
    for i in range(s_groups):

        plain1_1 = np.frombuffer(urandom(2 * n), dtype=np.uint16)
        plain1_2 = np.frombuffer(urandom(2 * n), dtype=np.uint16)

        plain2_1 = np.where(Y == 0, rol(plain1_1, rot[0]) ^ a[0], rol(plain1_1, rot[1]) ^ b[0])
        plain2_2 = np.where(Y == 0, rol(plain1_2, rot[0]) ^ a[1], rol(plain1_2, rot[1]) ^ b[1])


        cipher1_1, cipher1_2 = encrypt_simeck((plain1_1, plain1_2), keys)
        cipher2_1, cipher2_2 = np.where(Y == 0, encrypt_simeck((plain2_1, plain2_2), keys0),
                                        encrypt_simeck((plain2_1, plain2_2), keys1))

        cipher1_1r, cipher1_2r = dec_one_round_simeck((cipher1_1, cipher1_2), wkeys[-1])
        cipher2_1r, cipher2_2r = np.where(Y == 0, dec_one_round_simeck((cipher2_1, cipher2_2), wkeys0[-1]),
                                        dec_one_round_simeck((cipher2_1, cipher2_2), wkeys1[-1]))
                                        
        dl12 = np.where(Y == 0, cipher1_1r ^ ror(cipher2_1r,rot[0]), cipher1_1r ^ ror(cipher2_1r,rot[1]))
        dr12 = np.where(Y == 0, cipher1_2r ^ ror(cipher2_2r,rot[0]), cipher1_2r ^ ror(cipher2_2r,rot[1]))
    
        R1 = rol(cipher1_2r,5)&rol(cipher1_2r,0)^rol(cipher1_2r,1)^cipher1_1r
        R2 = np.where(Y == 0, rol(ror(cipher2_2r,rot[0]),5)&rol(ror(cipher2_2r,rot[0]),0)^rol(ror(cipher2_2r,rot[0]),1)^ror(cipher2_1r,rot[0]),
                      rol(ror(cipher2_2r,rot[1]),5)&rol(ror(cipher2_2r,rot[1]),0)^rol(ror(cipher2_2r,rot[1]),1)^ror(cipher2_1r,rot[1]))

        RR1 = cipher1_2r ^ rol(R1,5) & rol(R1,0) ^ rol(R1,1)
        RR2 = np.where(Y == 0, ror(cipher2_2r,rot[0]) ^ rol(R2,5) & rol(R2,0) ^ rol(R2,1),
                       ror(cipher2_2r,rot[1]) ^ rol(R2,5) & rol(R2,0) ^ rol(R2,1))

        X.append(dl12)
        X.append(dr12)
        X.append(R1^R2)
        X.append(RR1^RR2)


    XT = convert_to_binary(X, s_groups=s_groups)
    return XT, Y

def make_fixedkey_data(n, rounds, fixed_key, rot=(1, 0), a=(0x0, 0x2), b=(0x0, 0x40), s_groups=8): 

    Y = np.frombuffer(urandom(n), dtype=np.uint8)
    Y = Y & 1

    keys = expand_key_simeck(fixed_key, rounds)
    key0 = np.array([rol(fixed_key[0], rot[0]), rol(fixed_key[1], rot[0]), rol(fixed_key[2], rot[0]), rol(fixed_key[3], rot[0]) ^ a[1]], dtype=np.uint16)
    key1 = np.array([rol(fixed_key[0], rot[1]), rol(fixed_key[1], rot[1]), rol(fixed_key[2], rot[1]), rol(fixed_key[3], rot[1]) ^ b[1]], dtype=np.uint16)
    keys0 = expand_key_simeck(key0, rounds)
    keys1 = expand_key_simeck(key1, rounds)

    
    wkey = np.frombuffer(urandom(8), dtype=np.uint16)
    wkey0 = np.array([rol(wkey[0], rot[0]), rol(wkey[1], rot[0]), rol(wkey[2], rot[0]), rol(wkey[3], rot[0]) ^ a[1]], dtype=np.uint16)
    wkey1 = np.array([rol(wkey[0], rot[1]), rol(wkey[1], rot[1]), rol(wkey[2], rot[1]), rol(wkey[3], rot[1]) ^ b[1]], dtype=np.uint16)

    wkeys = expand_key_simeck(wkey, rounds)
    wkeys0 = expand_key_simeck(wkey0, rounds)
    wkeys1 = expand_key_simeck(wkey1, rounds)

    X = []
    
    for i in range(s_groups):

        plain1_1 = np.frombuffer(urandom(2 * n), dtype=np.uint16)
        plain1_2 = np.frombuffer(urandom(2 * n), dtype=np.uint16)

        plain2_1 = np.where(Y == 0, rol(plain1_1, rot[0]) ^ a[0], rol(plain1_1, rot[1]) ^ b[0])
        plain2_2 = np.where(Y == 0, rol(plain1_2, rot[0]) ^ a[1], rol(plain1_2, rot[1]) ^ b[1])

        cipher1_1, cipher1_2 = encrypt_simeck((plain1_1, plain1_2), keys)
        cipher2_1, cipher2_2 = np.where(Y == 0, encrypt_simeck((plain2_1, plain2_2), keys0),
                                        encrypt_simeck((plain2_1, plain2_2), keys1))

        
        cipher1_1r, cipher1_2r = dec_one_round_simeck((cipher1_1, cipher1_2), wkeys[-1])
        cipher2_1r, cipher2_2r = np.where(Y == 0, dec_one_round_simeck((cipher2_1, cipher2_2), wkeys0[-1]),
                                        dec_one_round_simeck((cipher2_1, cipher2_2), wkeys1[-1]))

        dl12 = np.where(Y == 0, cipher1_1r ^ ror(cipher2_1r, rot[0]), cipher1_1r ^ ror(cipher2_1r, rot[1]))
        dr12 = np.where(Y == 0, cipher1_2r ^ ror(cipher2_2r, rot[0]), cipher1_2r ^ ror(cipher2_2r, rot[1]))
    
        R1 = rol(cipher1_2r, 5) & rol(cipher1_2r, 0) ^ rol(cipher1_2r, 1) ^ cipher1_1r
        R2 = np.where(Y == 0, rol(ror(cipher2_2r, rot[0]), 5) & rol(ror(cipher2_2r, rot[0]), 0) ^ rol(ror(cipher2_2r, rot[0]), 1) ^ ror(cipher2_1r, rot[0]),
                      rol(ror(cipher2_2r, rot[1]), 5) & rol(ror(cipher2_2r, rot[1]), 0) ^ rol(ror(cipher2_2r, rot[1]), 1) ^ ror(cipher2_1r, rot[1]))

        RR1 = cipher1_2r ^ rol(R1, 5) & rol(R1, 0) ^ rol(R1, 1)
        RR2 = np.where(Y == 0, ror(cipher2_2r, rot[0]) ^ rol(R2, 5) & rol(R2, 0) ^ rol(R2, 1),
                       ror(cipher2_2r, rot[1]) ^ rol(R2, 5) & rol(R2, 0) ^ rol(R2, 1))

        X.append(dl12)
        X.append(dr12)
        X.append(R1 ^ R2)
        X.append(RR1 ^ RR2)

    XT = convert_to_binary(X, s_groups=s_groups)
    return XT, Y


def check_testvector_32():#用于验证算法的正确性
     #key= (0x1918,0x1110,0x0908,0x0100)
     key = (0x1918, 0x1110, 0x0908, 0x0100)
     pt = (0x6565, 0x6877)
     ks = expand_key_simeck(key,32)
     ct = encrypt_simeck(pt, ks)
     print(ct)
     p  = decrypt_simeck(ct, ks)
     print(hex(p[0]), hex(p[1]))
     if ((ct == (0x770d, 0x2c76))):
         print("Testvector verified.")
         return(1)
     else:
         print("Testvector not verified.")
         return(0)


#check_testvector_32()
