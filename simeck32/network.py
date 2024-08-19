import simeck32_rx as sp
import numpy as np
import math
from pickle import dump
import os
import matplotlib.pyplot as plt
import pandas as pd
from tensorflow.keras.callbacks import ModelCheckpoint, LearningRateScheduler
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Conv1D, Input, Reshape, Add, Flatten, BatchNormalization, Activation, Permute, GlobalAveragePooling1D, multiply, concatenate
from tensorflow.keras.regularizers import l2
from tensorflow.nn import dropout
import tensorflow as tf

wdir = './freshly_trained_nets/'

if not os.path.exists(wdir):
    os.makedirs(wdir)

def scheduler14(epoch):
    return 0.001 * math.exp(0.04 * (0 - epoch))

def cyclic_lr(num_epochs, high_lr, low_lr):
    res = lambda i: low_lr + ((num_epochs-1) - i % num_epochs)/(num_epochs-1) * (high_lr - low_lr)
    return res

def make_checkpoint(filename):
    res = ModelCheckpoint(filename, monitor='val_loss', save_best_only=True)
    return res

def get_dilation_rates():
    return [16, 8, 4, 2, 1]

def make_resnet(num_blocks=2, num_filters_1=32, num_filters_2=32, num_filters_3=32, num_outputs=1, d0=512, d1=64, d2=64, word_size=16, ks=3, depth=5, reg_param=0.0001, final_activation='sigmoid', s_groups=1, ks_value_1=1, ks_value_2=3, ks_value_3=3, dropout_value=0.8, se_ratio=16):
    inp = Input(shape=(int(s_groups * num_blocks * word_size * 2),))
    rs = Reshape((s_groups, int(num_blocks * word_size * 2)))(inp)
    dilation_rates = get_dilation_rates()
    
    #rs = tf.subtract(rs, 0.5)
    #rs = tf.divide(rs, 0.5)

    conv01 = Conv1D(num_filters_1, kernel_size=1, padding='same',
                    kernel_regularizer=l2(reg_param))(rs)
    conv02 = Conv1D(num_filters_1, kernel_size=5, padding='same',
                    kernel_regularizer=l2(reg_param))(rs)
    conv = concatenate([conv01, conv02], axis=-1)
    conv = BatchNormalization()(conv)
    conv = Activation('relu')(conv)
    
    dense0 = Dense(num_filters_1, kernel_regularizer=l2(reg_param))(conv);
    dense0 = BatchNormalization()(dense0);
    conv0 = Activation('relu')(dense0);
    
    shortcut = conv0    
    
    for dilation_rate in dilation_rates:
        conv1 = Conv1D(num_filters_2, kernel_size=2, padding='same', dilation_rate=dilation_rate, strides=1, kernel_regularizer=l2(reg_param))(shortcut)
        conv1 = BatchNormalization()(conv1)
        conv1 = Activation('relu')(conv1)

        se_input = conv1
        conv2 = GlobalAveragePooling1D()(se_input)
        conv2 = Reshape((1, num_filters_1))(conv2)
        conv2 = Dense(num_filters_1 // se_ratio, activation='relu', use_bias=False)(conv2)
        conv2 = Dense(num_filters_1, activation='sigmoid', use_bias=False)(conv2)
        conv2 = multiply([conv2, se_input])

        #conv2 = Conv1D(num_filters_3, kernel_size=1, padding='same', activation='relu', kernel_regularizer=l2(reg_param))(conv2)
        #conv2 = BatchNormalization()(conv2)
        
        shortcut = Add()([shortcut, conv2])
        
    flat1 = Flatten()(shortcut)
    dense0 = dropout(flat1, dropout_value)
    dense1 = Dense(d1, kernel_regularizer=l2(reg_param))(flat1)
    dense1 = BatchNormalization()(dense1)
    dense1 = Activation('relu')(dense1)
    dense2 = Dense(d2, kernel_regularizer=l2(reg_param))(dense1)
    dense2 = BatchNormalization()(dense2)
    dense2 = Activation('relu')(dense2)
    out = Dense(num_outputs, activation=final_activation, kernel_regularizer=l2(reg_param))(dense2)
    model = Model(inputs=inp, outputs=out)
    model.summary()
	
    return model
	
def get_dilation_ratess(input_size=64):
    """Helper function to determine the dilation rates of DBitNet given an input_size. """
    drs = []
    while input_size >= 8:
        drs.append(int(input_size / 2 - 1))
        input_size = input_size // 2

    return drs

def make_resnet_(input_size=64, n_filters=32, n_add_filters=16, num_blocks=2, num_filters_1=32, num_filters_2=32, num_filters_3=32, num_outputs=1, d0=512, d1=64, d2=64, word_size=16, ks=3, depth=5, reg_param=0.0001, final_activation='sigmoid', s_groups=1, ks_value_1=1, ks_value_2=3, ks_value_3=3, dropout_value=0.8, se_ratio=16):
  
  
    import tensorflow as tf
    from tensorflow.keras.models import Model
    from tensorflow.keras.layers import Input, Conv1D, Dense, Dropout, Lambda, concatenate, BatchNormalization, Activation, Add
    from tensorflow.keras.regularizers import l2
    
    dilation_ratess = get_dilation_ratess()
    d1 = 256 # TODO this can likely be reduced to 64.
    d2 = 64
    reg_param = 1e-5

    # define the input shape
    inputs = Input(shape=(input_size, 1))
    x = inputs

    # normalize the input data to a range of [-1, 1]:
    x = tf.subtract(x, 0.5)
    x = tf.divide(x, 0.5)

    for dilation_rate in dilation_ratess:
        ### wide-narrow blocks
        x = Conv1D(filters=n_filters,
                   kernel_size=2,
                   padding='valid',
                   dilation_rate=dilation_rate,
                   strides=1,
                   activation='relu')(x)
        x = BatchNormalization()(x)
        x_skip = x
        x = Conv1D(filters=n_filters,
                   kernel_size=2,
                   padding='causal',
                   dilation_rate=1,
                   activation='relu')(x)
        x = Add()([x, x_skip])
        x = BatchNormalization()(x)

        n_filters += n_add_filters

    ### prediction head
    out = tf.keras.layers.Flatten()(x)

    dense0 = Dense(d1, kernel_regularizer=l2(reg_param))(out);
    dense0 = BatchNormalization()(dense0);
    dense0 = Activation('relu')(dense0);
    dense1 = Dense(d1, kernel_regularizer=l2(reg_param))(dense0);
    dense1 = BatchNormalization()(dense1);
    dense1 = Activation('relu')(dense1);
    dense2 = Dense(d2, kernel_regularizer=l2(reg_param))(dense1);
    dense2 = BatchNormalization()(dense2);
    dense2 = Activation('relu')(dense2);
    out = Dense(1, activation='sigmoid', kernel_regularizer=l2(reg_param))(dense2)

    model = Model(inputs, out)
    model.summary()
    
    return model
	
def make_resnet__(num_blocks=2, num_filters_1=32, num_filters_2=32, num_filters_3=32, num_outputs=1, d0=512, d1=64, d2=64, word_size=16, ks=3, depth=5, reg_param=0.0001, final_activation='sigmoid', s_groups=1, ks_value_1=1, ks_value_2=3, ks_value_3=3, dropout_value=0.8,):
  #Input and preprocessing layers
  inp = Input(shape=(num_blocks * word_size * 2,));
  rs = Reshape((2 * num_blocks, word_size))(inp);
  perm = Permute((2,1))(rs);
  #add a single residual layer that will expand the data to num_filters channels
  #this is a bit-sliced layer
  conv0 = Conv1D(num_filters_1, kernel_size=1, padding='same', kernel_regularizer=l2(reg_param))(perm);
  conv0 = BatchNormalization()(conv0);
  conv0 = Activation('relu')(conv0);
  #add residual blocks
  shortcut = conv0;
  for i in range(10):
    conv1 = Conv1D(num_filters_2, kernel_size=ks, padding='same', kernel_regularizer=l2(reg_param))(shortcut);
    conv1 = BatchNormalization()(conv1);
    conv1 = Activation('relu')(conv1);
    conv2 = Conv1D(num_filters_2, kernel_size=ks, padding='same',kernel_regularizer=l2(reg_param))(conv1);
    conv2 = BatchNormalization()(conv2);
    conv2 = Activation('relu')(conv2);
    shortcut = Add()([shortcut, conv2]);
  #add prediction head
  flat1 = Flatten()(shortcut);
  dense1 = Dense(d1,kernel_regularizer=l2(reg_param))(flat1);
  dense1 = BatchNormalization()(dense1);
  dense1 = Activation('relu')(dense1);
  dense2 = Dense(d2, kernel_regularizer=l2(reg_param))(dense1);
  dense2 = BatchNormalization()(dense2);
  dense2 = Activation('relu')(dense2);
  out = Dense(num_outputs, activation=final_activation, kernel_regularizer=l2(reg_param))(dense2);
  model = Model(inputs=inp, outputs=out);
  model.summary()
  return(model);
  
def make_resnet___(num_blocks=2, num_filters_1=32, num_filters_2=32, num_filters_3=32, num_outputs=1, d0=512,d1=64, d2=64, word_size=16, ks=3,depth=5, reg_param=0.0001, final_activation='sigmoid',s_groups = 1,ks_value_1=1,ks_value_2=3,ks_value_3=3,dropout_value=0.8,se_ratio=16):
  inp = Input(shape=(int(s_groups * num_blocks*word_size * 2),))
  rs = Reshape((s_groups, int(num_blocks*word_size * 2)))(inp)
  #rs = Reshape((1, 80))(inp)
  #perm = Permute((2,1))(rs);

  conv0 = Conv1D(num_filters_1, kernel_size=ks_value_1, padding='same', kernel_regularizer=l2(reg_param))(rs)
  conv0 = BatchNormalization()(conv0)
  conv0 = Activation('relu')(conv0)

  dense0 = Dense(num_filters_1, kernel_regularizer=l2(reg_param))(conv0);
  dense0 = BatchNormalization()(dense0);
  conv0 = Activation('relu')(dense0);
  dense0 = Dense(num_filters_1, kernel_regularizer=l2(reg_param))(conv0);
  dense0 = BatchNormalization()(dense0);
  conv0 = Activation('relu')(dense0);
  
  '''
  #nonlocal
  conv_non = non_local_block(conv0, mode='embedded', compression=2)
  conv0 = Add()([conv0,conv_non])
  
  shortcut = conv0;

  se_ratio = 2
  se_input = shortcut
  conv2 = GlobalAveragePooling1D()(se_input)
  conv2 = Reshape((1, num_filters_1))(conv2)
  conv2 = Dense(num_filters_1 // se_ratio, activation='relu', use_bias=False)(conv2)
  conv2 = Dense(num_filters_1, activation='sigmoid', use_bias=False)(conv2)
  shortcut = multiply([conv2, se_input])

  shortcut = Add()([conv0,shortcut])
  '''
  
  shortcut = conv0
  
  for i in range(depth):
    conv1 = Conv1D(num_filters_2, kernel_size=ks_value_2, padding='same', kernel_regularizer=l2(reg_param))(shortcut)
    conv1 = BatchNormalization()(conv1)
    conv1 = Activation('relu')(conv1)
    conv2 = Conv1D(num_filters_3, kernel_size=ks_value_3, padding='same',kernel_regularizer=l2(reg_param))(conv1)
    conv2 = BatchNormalization()(conv2)
    conv2 = Activation('relu')(conv2)
    
    
    # SENet_module
    #se_ratio = 16
    se_input = conv2
    conv2 = GlobalAveragePooling1D()(se_input)
    conv2 = Reshape((1, num_filters_1))(conv2)
    conv2 = Dense(num_filters_1 // se_ratio, activation='relu', use_bias=False)(conv2)
    conv2 = Dense(num_filters_1, activation='sigmoid', use_bias=False)(conv2)
    conv2 = multiply([conv2, se_input])
    
    
    
    shortcut = Add()([shortcut, conv2])
  flat1 = Flatten()(shortcut)

  dense0 = dropout(flat1, dropout_value)

  '''
  dense0 = Dense(d0, kernel_regularizer=l2(reg_param))(dense0)
  dense0 = BatchNormalization()(dense0)
  dense0 = Activation('relu')(dense0)
  '''

  dense1 = Dense(d1,kernel_regularizer=l2(reg_param))(flat1)
  dense1 = BatchNormalization()(dense1)
  dense1 = Activation('relu')(dense1)
  dense2 = Dense(d2, kernel_regularizer=l2(reg_param))(dense1)
  dense2 = BatchNormalization()(dense2)
  dense2 = Activation('relu')(dense2)
  out = Dense(num_outputs, activation=final_activation, kernel_regularizer=l2(reg_param))(dense2)
  model = Model(inputs=inp, outputs=out)
  model.summary()
  return(model)
  

### FLOPs ###
#Create the model
model = make_resnet()

#Calculate FLOPs using TensorFlow profiler
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2
import tensorflow.python.keras.backend as K

#Define input shape based on model input
inp_shape = model.input_shape
inp_dtype = model.input.dtype

#Convert Keras model to ConcreteFunction
full_model = tf.function(lambda x: model(x))
concrete_function = full_model.get_concrete_function(
[tf.TensorSpec([1] + list(inp_shape[1:]), inp_dtype)])

#Get frozen ConcreteFunction
frozen_func = convert_variables_to_constants_v2(concrete_function)
frozen_func.graph.as_graph_def()

#Calculate FLOPs
run_meta = tf.compat.v1.RunMetadata()
opts = tf.compat.v1.profiler.ProfileOptionBuilder.float_operation()

#Optional: save printed results to file
flops = tf.compat.v1.profiler.profile(graph=frozen_func.graph, run_meta=run_meta, cmd='scope', options=opts)
flops = tf.compat.v1.profiler.profile(graph=frozen_func.graph, run_meta=run_meta, options=opts)

print(f"FLOPs: {flops.total_float_ops / 10 ** 9:.03} G")



def train_one_round(net, X, Y, X_eval, Y_eval, num_epochs, bs, lr, check):
    """Train the model for one round and return the training history."""
    history = net.fit(X, Y, epochs=num_epochs, batch_size=bs, verbose=1, validation_data=(X_eval, Y_eval), callbacks=[lr, check])
    return history

def train_distinguisher_staged(start_round, end_round, num_epochs, depth, filename, s_groups, bs, lr_choice, d0, d1, d2, ks_value_1, ks_value_2, ks_value_3, machine_name, dropout_value, num_filters_1, num_filters_2, num_filters_3, reg_param, high_lr, low_lr, lr_epoch, se_ratio):
    results = {}
    
    current_round = start_round
    net = make_resnet(depth=depth, reg_param=reg_param, s_groups=s_groups, d0=d0, d1=d1, d2=d2, ks_value_1=ks_value_1, ks_value_2=ks_value_2, ks_value_3=ks_value_3, dropout_value=dropout_value, num_filters_1=num_filters_1, num_filters_2=num_filters_2, num_filters_3=num_filters_3, se_ratio=se_ratio)
    net.compile(optimizer='Adam', loss='mse', metrics=['acc', tf.keras.metrics.TruePositives(), tf.keras.metrics.TrueNegatives(), tf.keras.metrics.FalsePositives(), tf.keras.metrics.FalseNegatives()])

    for next_round in range(start_round, end_round + 1):
        print(f"\nTraining for round {next_round} starts...")
        if next_round > start_round:
            best_weights_file = os.path.join(wdir, f'best{next_round - 1}depth{depth}.h5')
            net.load_weights(best_weights_file)
            print(f"Loading weights from round {next_round - 1}")

        # Create training and evaluation data
        X, Y = sp.make_train_data(10**7*2, next_round, s_groups=s_groups)
        X_eval, Y_eval = sp.make_train_data(10**6*2, next_round, s_groups=s_groups)

        # Create callbacks
        check = make_checkpoint(os.path.join(wdir, f'best{next_round}depth{depth}.h5'))
        lr = LearningRateScheduler(cyclic_lr(lr_epoch, high_lr, low_lr) if lr_choice == 'gohr' else scheduler14)

        # Train the model for the current round
        history = train_one_round(net, X, Y, X_eval, Y_eval, num_epochs, bs, lr, check)

        # Save training history and results
        max_val_acc = np.max(history.history['val_acc'])
        results[next_round] = max_val_acc

        print(f'Round {next_round}, Best validation accuracy: {max_val_acc}')

        # Abort training if validation accuracy is too low
        if max_val_acc <= 0.505:
            print(f"Training aborted at round {next_round} due to low validation accuracy.")
            break

        # Save detailed results for the current round
        save_training_results(history, next_round, num_epochs, depth, s_groups, bs, lr_choice, d0, d1, d2, ks_value_1, ks_value_2, ks_value_3, dropout_value, num_filters_1, num_filters_2, num_filters_3, reg_param, high_lr, low_lr, machine_name, se_ratio, lr_epoch, net)

    return net, results

def save_training_results(history, current_round, num_epochs, depth, s_groups, bs, lr_choice, d0, d1, d2, ks_value_1, ks_value_2, ks_value_3, dropout_value, num_filters_1, num_filters_2, num_filters_3, reg_param, high_lr, low_lr, machine_name, se_ratio, lr_epoch, net):
    import datetime
    curr_time = datetime.datetime.now()
    filename = f"ep{num_epochs}_round{current_round}_depth{depth}_group{s_groups}_bs{bs}_lr{lr_choice}_d0{d0}_d1{d1}_d2{d2}_ks{ks_value_1}{ks_value_2}{ks_value_3}_dp{dropout_value}_filter{num_filters_1}-{num_filters_2}-{num_filters_3}_reg{reg_param}_lr{high_lr}-{low_lr}_{machine_name}_lrepoch{lr_epoch}_{curr_time.year}-{curr_time.month}-{curr_time.day}-{curr_time.hour}-{curr_time.minute}-{curr_time.second}"
    repeat_filename = f"ep{num_epochs}_round{current_round}_depth{depth}_group{s_groups}_bs{bs}_lr{lr_choice}_d0{d0}_d1{d1}_d2{d2}_ks{ks_value_1}{ks_value_2}{ks_value_3}_dp{dropout_value}_filter{num_filters_1}-{num_filters_2}-{num_filters_3}_reg{reg_param}_lr{high_lr}-{low_lr}_{machine_name}_lrepoch{lr_epoch}"
    repeat_dir = os.path.join(wdir, f'repeat_data/{repeat_filename}/')
    if not os.path.exists(repeat_dir):
        os.makedirs(repeat_dir)
    print(f"Saving results to {repeat_dir}")

    excel_name = os.path.join(repeat_dir, f"{filename}_record.xlsx")
    print(f"Saving to Excel file: {excel_name}")
    try:
        if not os.path.exists(excel_name):
            dfData = {
                'epoch': [],
                'acc': [],
                'val_acc': [],
                'loss': [],
                'val_loss': []
            }
            df = pd.DataFrame(dfData)
            df.to_excel(excel_name, index=False)

        for epoch_cnt in range(len(history.history['acc'])):
            old_df = pd.read_excel(excel_name)
            new_df = {
                'epoch': [epoch_cnt],
                'acc': [history.history['acc'][epoch_cnt]],
                'val_acc': [history.history['val_acc'][epoch_cnt]],
                'loss': [history.history['loss'][epoch_cnt]],
                'val_loss': [history.history['val_loss'][epoch_cnt]]
            }
            new_df = pd.DataFrame(new_df)
            df = pd.concat([old_df, new_df])
            df.to_excel(excel_name, index=False)
    except Exception as e:
        print(f"Error saving to Excel file: {e}")

    # Save training history plots
    plt.plot(history.history['acc'])
    plt.plot(history.history['val_acc'])
    plt.title('Model accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Test'], loc='upper left')
    fig_name = os.path.join(repeat_dir, f"{filename}_train_history_acc.jpg")
    plt.savefig(fig_name)
    plt.cla()
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.title('Model loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Test'], loc='upper left')
    fig_name = os.path.join(repeat_dir, f"{filename}_train_history_loss.jpg")
    plt.savefig(fig_name)

    data_index = np.argmax(history.history['val_acc'])

    vaL_tp = history.history['val_true_positives'][data_index]
    vaL_tn = history.history['val_true_negatives'][data_index]
    vaL_fp = history.history['val_false_positives'][data_index]
    vaL_fn = history.history['val_false_negatives'][data_index]
    print("true positive rate: ", vaL_tp / (vaL_tp + vaL_fn))
    print("true negative rate: ", vaL_tn / (vaL_tn + vaL_fp))
    print("Best validation accuracy: ", np.max(history.history['val_acc']))

    repeat_excel_name = os.path.join(repeat_dir, f"record.xlsx")
    print(f"Saving to repeat Excel file: {repeat_excel_name}")
    try:
        if not os.path.exists(repeat_excel_name):
            dfData = {
                'epoch': [],
                'round': [],
                'depth': [],
                'group': [],
                'bs': [],
                'lr': [],
                'd0': [],
                'd1': [],
                'd2': [],
                'ks': [],
                'acc': [],
                'dropout': [],
                'num_filters': [],
                'machine': [],
                'reg_param': [],
                'high_lr': [],
                'low_lr': [],
                'TPR': [],
                'TNR': [],
                'totalParams': [],
                'train_acc': [],
                'curr_time': [],
                'lr_epoch': [],
                'max_acc_epoch': [],
                'se_ratio': []
            }
            df = pd.DataFrame(dfData)
            df.to_excel(repeat_excel_name, index=False)

        old_df = pd.read_excel(repeat_excel_name)
        new_df = {
            'epoch': [num_epochs],
            'round': [current_round],
            'depth': [depth],
            'group': [s_groups],
            'bs': [bs],
            'lr': [lr_choice],
            'd0': [d0],
            'd1': [d1],
            'd2': [d2],
            'ks': [f"{ks_value_1}{ks_value_2}{ks_value_3}"],
            'acc': [np.max(history.history['val_acc'])],
            'dropout': [dropout_value],
            'num_filters': [f"{num_filters_1}-{num_filters_2}-{num_filters_3}"],
            'machine': [machine_name],
            'reg_param': [reg_param],
            'high_lr': [high_lr],
            'low_lr': [low_lr],
            'totalParams': [np.sum([np.prod(v.get_shape()) for v in net.trainable_weights]) + np.sum([np.prod(v.get_shape()) for v in net.non_trainable_weights])],
            'train_acc': [history.history['acc'][data_index]],
            'curr_time': [f"{curr_time.year}-{curr_time.month}-{curr_time.day}-{curr_time.hour}-{curr_time.minute}-{curr_time.second}"],
            'TPR': [vaL_tp / (vaL_tp + vaL_fn)],
            'TNR': [vaL_tn / (vaL_tn + vaL_fp)],
            'lr_epoch': [lr_epoch],
            'max_acc_epoch': [data_index + 1],
            'se_ratio': [se_ratio]
        }
        new_df = pd.DataFrame(new_df)
        df = pd.concat([old_df, new_df])
        df.to_excel(repeat_excel_name, index=False)
    except Exception as e:
        print(f"Error saving to repeat Excel file: {e}")

    excel_name = os.path.join(wdir, "all_record.xlsx")
    print(f"Saving to all records Excel file: {excel_name}")
    try:
        if not os.path.exists(excel_name):
            dfData = {
                'epoch': [],
                'round': [],
                'depth': [],
                'group': [],
                'bs': [],
                'lr': [],
                'd0': [],
                'd1': [],
                'd2': [],
                'ks': [],
                'acc': [],
                'dropout': [],
                'num_filters': [],
                'machine': [],
                'reg_param': [],
                'high_lr': [],
                'low_lr': [],
                'TPR': [],
                'TNR': [],
                'totalParams': [],
                'train_acc': [],
                'curr_time': [],
                'lr_epoch': [],
                'max_acc_epoch': [],
                'se_ratio': []
            }
            df = pd.DataFrame(dfData)
            df.to_excel(excel_name, index=False)

        old_df = pd.read_excel(excel_name)
        new_df = {
            'epoch': [num_epochs],
            'round': [current_round],
            'depth': [depth],
            'group': [s_groups],
            'bs': [bs],
            'lr': [lr_choice],
            'd0': [d0],
            'd1': [d1],
            'd2': [d2],
            'ks': [f"{ks_value_1}{ks_value_2}{ks_value_3}"],
            'acc': [np.max(history.history['val_acc'])],
            'dropout': [dropout_value],
            'num_filters': [f"{num_filters_1}-{num_filters_2}-{num_filters_3}"],
            'machine': [machine_name],
            'reg_param': [reg_param],
            'high_lr': [high_lr],
            'low_lr': [low_lr],
            'totalParams': [np.sum([np.prod(v.get_shape()) for v in net.trainable_weights]) + np.sum([np.prod(v.get_shape()) for v in net.non_trainable_weights])],
            'train_acc': [history.history['acc'][data_index]],
            'curr_time': [f"{curr_time.year}-{curr_time.month}-{curr_time.day}-{curr_time.hour}-{curr_time.minute}-{curr_time.second}"],
            'TPR': [vaL_tp / (vaL_tp + vaL_fn)],
            'TNR': [vaL_tn / (vaL_tn + vaL_fp)],
            'lr_epoch': [lr_epoch],
            'max_acc_epoch': [data_index + 1],
            'se_ratio': [se_ratio]
        }
        new_df = pd.DataFrame(new_df)
        df = pd.concat([old_df, new_df])
        df.to_excel(excel_name, index=False)
    except Exception as e:
        print(f"Error saving to all records Excel file: {e}")

    return net, history
