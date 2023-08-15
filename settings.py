#Defines all the global variables for the GUI

#In the beginning user will have to change the base_path which contains all the GUI, SUNS, TUNCAT
#so that the code is interconnected.
import numpy as np 
import h5py

global myList, myData, myVideos, Params_Pre, Params_unmix

myList = {'video_name':'', 'mask_path':'', 'GTpred': False, 'SUNS_path':'C:/Users/sungg/Shallow-UNet-Neuron-Segmentation_SUNS', 
          'TUN_path': 'C:/Users/sungg/Downloads/Gong 2023 Summer/pyQT/TUnCaT', 'base_path':'', 'cindex':0, 'num_train_per': 2400}

myData = {'preprocess_data': 0, 'spatial_weight':0, 'temp_data': 0, 'temporal_unmixing':0, 'video_input': 0 , "start": 0}

myVideos = {'v1':0, 'v2': 0, 'v3': 0, 'v4': 0, 
            'v5':0, 'v6': 0, 'v7':0, 'v8':0, 'v9':0, 
            'GT1': 0, 'GT2': 0, 'GT3': 0, 'GT4': 0, 
            'GT5': 0, 'GT6': 0, 'GT7': 0, 'GT8': 0, 'GT9': 0,
            'v1Name':'', 'v2Name': '', 'v3Name': '', 'v4Name': '', 
            'v5Name':'', 'v6Name': '', 'v7Name': '', 'v8Name': '', 'v9Name': '',
            'GT1Name':'', 'GT2Name':'', 'GT3Name':'', 'GT4Name':'',
            'GT5Name':'', 'GT6Name':'', 'GT7Name':'', 'GT8Name':'', 'GT9Name': '',
            'v1Loc':'', 'v2Loc': '', 'v3Loc': '', 'v4Loc': '', 
            'GT1Loc':'', 'GT2Loc':'', 'GT3Loc':'', 'GT4Loc':''}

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
              'useMP': True, 'BATCH_SIZE': int(20), 'display': True,'gauss_filt_size': 37.5,
              'num_median_approx': 1000, 'Poisson_filt': Poisson_filt}


Params_unmix = {'list_alpha': [1], 'multi_alpha': True, 'Qclip': 0, 'th_pertmin': 1, 'epsilon': 0,
                'th_residual': 0, 'nbin': 1, 'bin_option': 'downsample', 'flexible_alpha': True}
