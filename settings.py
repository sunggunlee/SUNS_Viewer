#Defines all the global variables for the GUI
import numpy as np 
import h5py

global myList, myData, Params_Pre

myList = {'video_name':'', 'GTpred': False, 'SUNS_path':'C:/Users/sungg/Shallow-UNet-Neuron-Segmentation_SUNS'}

myData = {'preprocess_data': 0, 'spatial_weight':0, 'temp_data': 0}

#%% myList
#0 Preprocess video name
#1 GTpred: Variable that tracks if Cell segmentation algorithm has been run before
#2 Path to the SUNS folder (NEED TO CHANGE FOR USER)

#%% myData 
#0 pre-processed Video information 
#1 spatial weights of test video
#2 active time of test video


#-----------------------FROM SUNS-----------------------------#
Mag = 6/8 # spatial magnification compared to ABO videos (0.785 um/pixel). # Mag = 0.785 / pixel_size

# %% set pre-processing parameters
gauss_filt_size = 50*Mag # standard deviation of the spatial Gaussian filter in pixels
num_median_approx = 1000 # number of frames used to caluclate median and median-based standard deviation
filename_TF_template = myList['SUNS_path']+'/demo/YST_spike_tempolate.h5' # File name storing the temporal filter kernel
h5f = h5py.File(filename_TF_template,'r')
Poisson_filt = np.array(h5f['filter_tempolate']).squeeze().astype('float32')
h5f.close()
Poisson_filt = Poisson_filt[Poisson_filt>np.exp(-1)] # temporal filter kernel
Poisson_filt = Poisson_filt/Poisson_filt.sum()
# # Alternative temporal filter kernel using a single exponential decay function
# decay = 0.8 # decay time constant (unit: second)
# leng_tf = np.ceil(rate_hz*decay)+1
# Poisson_filt = np.exp(-np.arange(leng_tf)/rate_hz/decay)
# Poisson_filt = (Poisson_filt / Poisson_filt.sum()).astype('float32')



# Default params from demo_train_CNN_params.py in SUNS
Params_pre = {'useSF': False, 'useTF': True, 'useSNR': True, 'med_subtract': False, 
              'prealloc': False, 'useWT': False, 'load_exist': False, 'use_validation': True, 
              'useMP': True, 'BATCH_SIZE': 20, 'display': True,'gauss_filt_size': float(37.5),
              'num_median_approx': int(1000), 'Poisson_filt': Poisson_filt}

