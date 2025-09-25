import os

class CONSTANTS():
    def __init__(self):

        """
        Stores constants/variables that are frequently used across different files and classes.
        CONTENTS:
        - varname_translation_dict --> converts from my naming conventions for the variables, to how they're actually named in the .grib2 files. Should be used in xarray variable selection, e.g. "xr_dataset[varname_translation_dict["pressurf"]]"
        - urma_selection_dict --> to be used in xarray call as backend_kwargs for loading an URMA file with multiple levels (e.g. the data in Regridded_URMA). Note the keys are the actual var names, so should go through varname_translation_dict, e.g. "backend_kwargs=urma_selection_dict[varname_translation_dict["pressurf"]]"
        - Means and stddevs for variables over the larger western domain, as they're non-trivial to compute. Should be used for normalization in the Dataset class, and for de-normalization in plotting funcs (though can just set the means and stddevs in the Dataset class and existing code will work). 
            - Structured as dictionaries, split on HRRR/URMA and again on means/stddevs. Each dict has 2 levels: first select 'train' or 'test' as needed, then '[var_name]' to get the quantity.
            - (UPDATE 8/28) Using weighted average of precomputed means and stddevs, rounded to 6 sig figs. Same for HRRR and URMA
        - Commonly used directory paths
        - patch_selection_dict --> dict containing the indexes of selection for the patch training method. As of 2025-09-09, these are relative to the western domain indexing (800x800), so if the training set is expanded to all of CONUS, these will need to be changed
        
        - IDX_MIN_LON, IDX_MIN_LAT = lon/lat of southwesternmost grid point of domain. Currently set up for larger west coast domain.
        - IMG_SIZE_LON, IMG_SIZE_LAT = size of domain in pixels (i.e. grid cells). Currently set up for larger west coast domain.
            !!! LEGACY VALUES FOR CO DOMAIN, HRRR GRID !!!
                IDX_MIN_LON = 596
                IDX_MIN_LAT = 645
                IMG_SIZE_LON = 180
                IMG_SIZE_LAT = 180
            !!! LEGACY VALUES FOR CO DOMAIN, URMA GRID !!!
                IDX_MIN_LON = 796 
                IDX_MIN_LAT = 645 
                IMG_SIZE_LON = 180
                IMG_SIZE_LAT = 180
        """
        
        self.varname_translation_dict = {"pressurf":"sp",
                                         "t2m":"t2m",
                                         "d2m":"d2m",
                                         "spfh2m":"sh2",
                                         "u10m":"u10",
                                         "v10m":"v10"}
        
        self.urma_var_select_dict = {"sp":{'filter_by_keys':{'typeOfLevel': 'surface'}},
                                     "t2m":{'filter_by_keys':{'typeOfLevel': 'heightAboveGround','level':2}}, 
                                     "d2m":{'filter_by_keys':{'typeOfLevel': 'heightAboveGround','level':2}}, 
                                     "sh2":{'filter_by_keys':{'typeOfLevel': 'heightAboveGround','level':2}},
                                     "u10":{'filter_by_keys':{'typeOfLevel': 'heightAboveGround','level':10}},
                                     "v10":{'filter_by_keys':{'typeOfLevel': 'heightAboveGround','level':10}}}

        # For plot labeling purposes
        self.varname_units_dict = {"pressurf":"Pa",
                                   "t2m":"deg C",
                                   "d2m":"deg C",
                                   "spfh2m":"kg/kg",
                                   "u10m":"m/s",
                                   "v10m":"m/s"}
        
        
        self.hrrr_means_dict = {'train':{'pressurf':88264.4,
                                         't2m':284.451, 
                                         'd2m':273.703, 
                                         'spfh2m':0.00529336, 
                                         'u10m':1.17153, 
                                         'v10m':-0.313557}, 
                                'test':{'pressurf':88250.4,
                                         't2m':284.61, 
                                         'd2m':273.83, 
                                         'spfh2m':0.00530784, 
                                         'u10m':1.19730, 
                                         'v10m':-0.339266} }
        
        self.hrrr_stddevs_dict = {'train':{'pressurf':8493.89,
                                         't2m':11.0624, 
                                         'd2m':9.32916, 
                                         'spfh2m':0.00311317, 
                                         'u10m':3.14697, 
                                         'v10m':3.69828}, 
                                  'test':{'pressurf':8490.22,
                                         't2m':10.9822, 
                                         'd2m':9.14753, 
                                         'spfh2m':0.00306908, 
                                         'u10m':3.14104, 
                                         'v10m':3.71392} }
        
        self.urma_means_dict = {'train':{'pressurf':88264.4,
                                         't2m':284.451, 
                                         'd2m':273.703, 
                                         'spfh2m':0.00529336, 
                                         'u10m':1.17153, 
                                         'v10m':-0.313557}, 
                                'test':{'pressurf':88250.4,
                                         't2m':284.61, 
                                         'd2m':273.83, 
                                         'spfh2m':0.00530784, 
                                         'u10m':1.19730, 
                                         'v10m':-0.339266} }

        self.urma_stddevs_dict = {'train':{'pressurf':8493.89,
                                         't2m':11.0624, 
                                         'd2m':9.32916, 
                                         'spfh2m':0.00311317, 
                                         'u10m':3.14697, 
                                         'v10m':3.69828}, 
                                  'test':{'pressurf':8490.22,
                                         't2m':10.9822, 
                                         'd2m':9.14753, 
                                         'spfh2m':0.00306908, 
                                         'u10m':3.14104, 
                                         'v10m':3.71392} }
        
        
        
        # These are for the extended URMA grid (2345 lon x 1597 lat) which URMA and regridded HRRR should both live on
        # Problematic for Smartinit, which lives on the regular NDFD grid (2145 x 1377) !
        self.IDX_MIN_LON = 250
        self.IDX_MIN_LAT = 400
        self.IMG_SIZE_LON = 800
        self.IMG_SIZE_LAT = 800

        ## Common directories 
        self.DIR_TRAIN_TEST = f"/scratch3/BMC/wrfruc/aschein/Train_Test_Files"
        self.DIR_UNET_MAIN = os.getcwd() #f"/scratch3/BMC/wrfruc/aschein/UNet_main"
        self.DIR_TRAINED_MODELS = f"{os.getcwd()}/Trained_models" #f"/scratch3/BMC/wrfruc/aschein/UNet_main/Trained_models"
        self.DIR_SMARTINIT_DATA = f"/scratch3/BMC/wrfruc/aschein/SMARTINIT_STUFF/smartinit_2024/output_files"

        ## Indexes for selection of patches for training
        PATCH_SIZE=160

        #Define the anchor point - here, (0,0) = southwest corner of domain
        SW_CORNER_LON_IDX=0 
        SW_CORNER_LAT_IDX=0 
        
        # Going to need a lot of references, so it's easier to just hardcode these
        LON_1 = SW_CORNER_LON_IDX+0*PATCH_SIZE
        LON_2 = SW_CORNER_LON_IDX+1*PATCH_SIZE
        LON_3 = SW_CORNER_LON_IDX+2*PATCH_SIZE
        LON_4 = SW_CORNER_LON_IDX+3*PATCH_SIZE
        LON_5 = SW_CORNER_LON_IDX+4*PATCH_SIZE
        LON_6 = SW_CORNER_LON_IDX+5*PATCH_SIZE
        
        LAT_1 = SW_CORNER_LAT_IDX+0*PATCH_SIZE
        LAT_2 = SW_CORNER_LAT_IDX+1*PATCH_SIZE
        LAT_3 = SW_CORNER_LAT_IDX+2*PATCH_SIZE
        LAT_4 = SW_CORNER_LAT_IDX+3*PATCH_SIZE
        LAT_5 = SW_CORNER_LAT_IDX+4*PATCH_SIZE
        LAT_6 = SW_CORNER_LAT_IDX+5*PATCH_SIZE
        
        #Patches run from SW corner, to the east, then back to the next row above, etc. Patch 25 = most northeasterly part of domain
        
        # --------------------------
        # | 21 | 22 | 23 | 24 | 25 |
        # --------------------------
        # | 16 | 17 | 18 | 19 | 20 |
        # --------------------------
        # | 11 | 12 | 13 | 14 | 15 |
        # --------------------------
        # | 6  | 7  | 8  | 9  | 10 |
        # --------------------------
        # | 1  | 2  | 3  | 4  | 5  |
        # --------------------------

        # ^ N
        #     > E
        
        self.patch_selection_dict = {1:{'west_lon_idx':LON_1, 'east_lon_idx':LON_2, 'south_lat_idx':LAT_1, 'north_lat_idx':LAT_2},
                                    2:{'west_lon_idx':LON_2, 'east_lon_idx':LON_3, 'south_lat_idx':LAT_1, 'north_lat_idx':LAT_2},
                                    3:{'west_lon_idx':LON_3, 'east_lon_idx':LON_4, 'south_lat_idx':LAT_1, 'north_lat_idx':LAT_2},
                                    4:{'west_lon_idx':LON_4, 'east_lon_idx':LON_5, 'south_lat_idx':LAT_1, 'north_lat_idx':LAT_2},
                                    5:{'west_lon_idx':LON_5, 'east_lon_idx':LON_6, 'south_lat_idx':LAT_1, 'north_lat_idx':LAT_2},
                                    6:{'west_lon_idx':LON_1, 'east_lon_idx':LON_2, 'south_lat_idx':LAT_2, 'north_lat_idx':LAT_3},
                                    7:{'west_lon_idx':LON_2, 'east_lon_idx':LON_3, 'south_lat_idx':LAT_2, 'north_lat_idx':LAT_3},
                                    8:{'west_lon_idx':LON_3, 'east_lon_idx':LON_4, 'south_lat_idx':LAT_2, 'north_lat_idx':LAT_3},
                                    9:{'west_lon_idx':LON_4, 'east_lon_idx':LON_5, 'south_lat_idx':LAT_2, 'north_lat_idx':LAT_3},
                                    10:{'west_lon_idx':LON_5, 'east_lon_idx':LON_6, 'south_lat_idx':LAT_2, 'north_lat_idx':LAT_3},
                                    11:{'west_lon_idx':LON_1, 'east_lon_idx':LON_2, 'south_lat_idx':LAT_3, 'north_lat_idx':LAT_4},
                                    12:{'west_lon_idx':LON_2, 'east_lon_idx':LON_3, 'south_lat_idx':LAT_3, 'north_lat_idx':LAT_4},
                                    13:{'west_lon_idx':LON_3, 'east_lon_idx':LON_4, 'south_lat_idx':LAT_3, 'north_lat_idx':LAT_4},
                                    14:{'west_lon_idx':LON_4, 'east_lon_idx':LON_5, 'south_lat_idx':LAT_3, 'north_lat_idx':LAT_4},
                                    15:{'west_lon_idx':LON_5, 'east_lon_idx':LON_6, 'south_lat_idx':LAT_3, 'north_lat_idx':LAT_4},
                                    16:{'west_lon_idx':LON_1, 'east_lon_idx':LON_2, 'south_lat_idx':LAT_4, 'north_lat_idx':LAT_5},
                                    17:{'west_lon_idx':LON_2, 'east_lon_idx':LON_3, 'south_lat_idx':LAT_4, 'north_lat_idx':LAT_5},
                                    18:{'west_lon_idx':LON_3, 'east_lon_idx':LON_4, 'south_lat_idx':LAT_4, 'north_lat_idx':LAT_5},
                                    19:{'west_lon_idx':LON_4, 'east_lon_idx':LON_5, 'south_lat_idx':LAT_4, 'north_lat_idx':LAT_5},
                                    20:{'west_lon_idx':LON_5, 'east_lon_idx':LON_6, 'south_lat_idx':LAT_4, 'north_lat_idx':LAT_5},
                                    21:{'west_lon_idx':LON_1, 'east_lon_idx':LON_2, 'south_lat_idx':LAT_5, 'north_lat_idx':LAT_6},
                                    22:{'west_lon_idx':LON_2, 'east_lon_idx':LON_3, 'south_lat_idx':LAT_5, 'north_lat_idx':LAT_6},
                                    23:{'west_lon_idx':LON_3, 'east_lon_idx':LON_4, 'south_lat_idx':LAT_5, 'north_lat_idx':LAT_6},
                                    24:{'west_lon_idx':LON_4, 'east_lon_idx':LON_5, 'south_lat_idx':LAT_5, 'north_lat_idx':LAT_6},
                                    25:{'west_lon_idx':LON_5, 'east_lon_idx':LON_6, 'south_lat_idx':LAT_5, 'north_lat_idx':LAT_6}}

        
      

        