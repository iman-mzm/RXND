import numpy as np
from os import urandom


def block_size():
    return(96)

def WORD_SIZE():
    return(48)

def key_words():
    return(2)

def const_seq():
    return(8)

def all_round():
    return(54)

MOD_MASK = (2 ** WORD_SIZE()) - 1
c = MOD_MASK ^ 3

def rol(x,k):
    return(((x << k) & MOD_MASK) | (x >> (WORD_SIZE() - k)));

def ror(x,k):
    return((x >> k) | ((x << (WORD_SIZE() - k)) & MOD_MASK));

Z0 = [1,1,1,1,1,0,1,0,0,0,1,0,0,1,0,1,0,1,1,0,0,0,0,1,1,1,0,0,1,1,0]
Z1 = [1,0,0,0,1,1,1,0,1,1,1,1,1,0,0,1,0,0,1,1,0,0,0,0,1,0,1,1,0,1,0,1,0,0,0,1,1,1,0,1,1,1,1,1,0,0,1,0,0,1,1,0,0,0,0,1,0,1,1,0,1,0]
Z2 = [1,0,1,0,1,1,1,1,0,1,1,1,0,0,0,0,0,0,1,1,0,1,0,0,1,0,0,1,1,0,0,0,1,0,1,0,0,0,0,1,0,0,0,1,1,1,1,1,1,0,0,1,0,1,1,0,1,1,0,0,1,1]
Z3 = [1,1,0,1,1,0,1,1,1,0,1,0,1,1,0,0,0,1,1,0,0,1,0,1,1,1,1,0,0,0,0,0,0,1,0,0,1,0,0,0,1,0,1,0,0,1,1,1,0,0,1,1,0,1,0,0,0,0,1,1,1,1]

def left_round(value, shiftBits):
	t1 = (value >> (WORD_SIZE() - shiftBits)) ^ (value << shiftBits)
	t2 = ((2 ** WORD_SIZE()) - 1)
	return t1 & t2

def right_round(value, shiftBits):
	t1 = (value << (WORD_SIZE() - shiftBits)) ^ (value >> shiftBits)
	t2 = ((2 ** WORD_SIZE()) - 1)
	return t1 & t2

def enc_one_round(p,k):
    x,y=p[0],p[1]
    tmp=x
    x=y^((left_round(x,1))&(left_round(x,8)))^(left_round(x,2))^k
    y=tmp
    return (x,y)

def dec_one_round(c, k):
    x,y=c[0],c[1]
    tmp=y
    y=x^k^(left_round(y,2))^((left_round(y,1))&(left_round(y,8)))
    x=tmp
    return (x,y)

def expand_keys(k,t):
    subkey= [0 for i in range(t)]
    c=pow(2,WORD_SIZE())-4
    m=key_words()
    for i in range(0,m):
        subkey[i]=k[m-1-i]
    for i in range(m,t):
        tmp=right_round(subkey[i-1], 3)
        if (m==4):
            tmp=tmp^subkey[i-3]
        tmp=tmp^(right_round(tmp,1))
        subkey[i]=c^Z2[(i-m)%62]^tmp^subkey[i-m]
    return(subkey)

def expand_key_1(k):
    subkey= [0]
    m=key_words()
    subkey[0]=k[m-1]
    return(subkey)

def encrypt_simon(p,ks):
    x,y= p[0],p[1]
    for k in ks:
        x,y=enc_one_round((x,y), k)
    return(x,y)

def decrypt(c, ks):
    x, y = c[0], c[1]
    
    for k in reversed(ks):
        x, y = dec_one_round((x,y), k)
    return(x,y)
    
def check_testvector():
    key= (0x0d0c0b0a0908, 0x050403020100)
    pt = (0x2072616c6c69, 0x702065687420)
    ks = expand_keys(key,52)
    ct = encrypt_simon(pt, ks)
    p  = decrypt(ct, ks)
    if ((ct == (0x602807a462b4, 0x69063d8ff082))and(p == (0x2072616c6c69, 0x702065687420))):
        print("Testvector verified.")
        return(1)
    else:
        print("Testvector not verified.")
        return(0)

check_testvector()


def convert_to_binary(arr,s_groups=1):
  X = np.zeros((4 * WORD_SIZE() * s_groups,len(arr[0])),dtype=np.uint8) 
  for i in range(4 * WORD_SIZE() * s_groups):
    index = i // WORD_SIZE() 
    offset = WORD_SIZE() - (i % WORD_SIZE()) - 1
    X[i] = (arr[index] >> offset) & 1
  X = X.transpose() 
  return(X)
  
def make_train_data(n, rounds, rot=(1, 0), a=(0x0,0x6), b=(0x0,0x2), s_groups=1):
    Y = np.frombuffer(urandom(n), dtype=np.uint8)
    Y = Y & 1
    key = np.frombuffer(urandom(16 * n), dtype=np.uint64) & MOD_MASK
    key = key.reshape(2, -1)
    key0 = np.array([rol(key[0], rot[0]), rol(key[1], rot[0])], dtype=np.uint64)
    key1 = np.array([rol(key[0], rot[1]), rol(key[1], rot[1])], dtype=np.uint64)

    keys = expand_keys(key, rounds)
    keys0 = expand_keys(key0, rounds)
    keys1 = expand_keys(key1, rounds)

    X = []
    for i in range(s_groups):

        plain1_1 = np.frombuffer(urandom(8 * n), dtype=np.uint64) & MOD_MASK
        plain1_2 = np.frombuffer(urandom(8 * n), dtype=np.uint64) & MOD_MASK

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

    XT = convert_to_binary(X, s_groups=s_groups)

    return XT, Y
  
#x , y =  make_train_data(10, 10)
#print(len(x[0]))