
from FunctionsAndClasses.HEADER_torch import *
from FunctionsAndClasses.HEADER_utilities import *
from FunctionsAndClasses.HEADER_plotting import *
from FunctionsAndClasses.HEADER_HRRR_URMA_Datasets_AllVars import *
from FunctionsAndClasses.DefineModelAttributes import *
from FunctionsAndClasses.CONSTANTS import *

from FunctionsAndClasses.UNet_simple import *

######################################################################################################################################################

def TrainOneModel(current_model_attrs,
                  resume_from_checkpoint=False,
                  additional_epochs=0,
                  catch_loss_explosion=True,
                  NUM_GPUS_TO_USE=2, 
                  NUM_WORKERS=4,
                  TRAINING_LOG_FILEPATH = None,
                  TRAINED_MODEL_SAVEPATH = None
                 ):
    """
    Fully trains one model, whose attributes have already been defined before being fed to this function
    Defaults to using 2 GPUs (default per Ursa interactive node) but this is tunable with input params
    
    Inputs:
        - current_model_attrs = DefineModelAttributes object whose parameters have already been defined. 
            - MUST INVOKE THE FOLLOWING CLASS METHODS AHEAD OF TIME:
                - .create_dataset()
                - .set_model_architecture() (or otherwise set model architecture)
        - resume_from_checkpoint = bool to define if an existing model will be loaded from the input model's .savename and continue to be trained
            - Reads the # of epochs the model WAS trained for from current_model_attrs.NUM_EPOCHS, so make sure this was correctly set from set_model_attrs_from_savename() or manually set! This function will then continue to train for additional_epochs (e.g. if model was trained for 20 epochs, then called in this function with additional_epochs=80, the result will have been trained for, effectively, 100 epochs)
            - Sets current_model_attrs.NUM_EPOCHS to that+additional_epochs, so savename will be correct
            - TO DO (as of 2025-09-11): implement a better save than just the model weights; should include epoch #, optimizer weights as well
        - additional_epochs = int of the # of epochs to train for, if resume_from_checkpoint=True
        - catch_loss_explosion = bool to control if the model gets reverted if its loss explodes. Should generally be true, but manually set to False when training on experimental model architectures that .set_model_architecture can't handle
        - NUM_GPUS_TO_USE = int for # GPUs to use with DataParallel and num_workers
        - NUM_WORKERS = int to set # workers per GPU. With patches dataset, should be set higher than 4 - be careful of exceeding the requested # of CPUs though!
        - TRAINING_LOG_FILEPATH = filepath to save training log to, including file name - should generally not be changed unless training multiple models simultaneously
        - TRAINED_MODEL_SAVEPATH = filepath to save trained models to - might need to differ if doing different losses, num epochs, etc
    """
    
    MULTIGPU_BATCH_SIZE = current_model_attrs.BATCH_SIZE*NUM_GPUS_TO_USE

    if resume_from_checkpoint:
        upper_bound = additional_epochs+1
        print(f"Resuming from previous model checkpoint")
        current_model_attrs.model.load_state_dict(torch.load(f"{TRAINED_MODEL_SAVEPATH}/{current_model_attrs.savename}.pt", weights_only=True))
        print(f"Model weights loaded from {current_model_attrs.savename}.pt")
        current_model_attrs.NUM_EPOCHS = current_model_attrs.NUM_EPOCHS + additional_epochs
        current_model_attrs.create_save_name()
        print(f"New model savename = {current_model_attrs.savename}")
    else:
        upper_bound = current_model_attrs.NUM_EPOCHS+1
        
    device = torch.device("cuda")
    current_model_attrs.model = nn.DataParallel(current_model_attrs.model, device_ids=[i for i in range(NUM_GPUS_TO_USE)])
    current_model_attrs.model.to(device)
    
    if not os.path.exists(f"{TRAINED_MODEL_SAVEPATH}/{current_model_attrs.savename}.pt"):
        appendation = ""
    else: #model under that name already exists
        print(f"A model under {current_model_attrs.savename} already exists in the save directory! Change that model's name, or otherwise ensure non overlapping names")
        appendation = "_nonoverlapping"
        print(f"Running script with model name {current_model_attrs.savename}{appendation}")
    
    with open(TRAINING_LOG_FILEPATH, "a") as file: 
        now = dt.datetime.now()
        current_time = now.strftime("%Y-%m-%d %H:%M:%S")
        file.write(f"Starting {current_model_attrs.savename} | Current time = {current_time} \n")
    
    # current_model_attrs.create_dataset()
    current_model_dataloader = DataLoader(current_model_attrs.dataset, 
                                          batch_size=MULTIGPU_BATCH_SIZE, 
                                          shuffle=True, 
                                          num_workers=NUM_WORKERS*NUM_GPUS_TO_USE, 
                                          pin_memory=True, 
                                          persistent_workers=True) #persistent_workers added 2025-08-25

    with open(TRAINING_LOG_FILEPATH, "a") as file:
        now = dt.datetime.now()
        current_time = now.strftime("%Y-%m-%d %H:%M:%S")
        file.write(f"Data loaded | Current time = {current_time} \n")
    
    

    optimizer = torch.optim.AdamW(current_model_attrs.model.parameters(), lr=1e-4, betas=[0.5,0.999])
    loss_function = torch.nn.L1Loss() #Might want to use L2 loss or RMSE... maybe revisit this
    
    current_model_attrs.model.train()
    
    lowest_loss = 999
    previous_epoch_loss = 999
    consecutive_failure_counter = 0
    
    for epoch in range(1,upper_bound):
        epoch_loss = 0.0
        start = time.time()
        for i, (inputs,labels) in enumerate(current_model_dataloader):    
            start_batch = time.time()            
            inputs = inputs.to(device)
            labels = labels.to(device)
    
            optimizer.zero_grad()
    
            outputs = current_model_attrs.model(inputs.float()) #weird datatype mismatching... for some reason it's seeing HRRR data as double
            loss = loss_function(outputs,labels)
            loss.backward()
            optimizer.step()
    
            epoch_loss += loss.item()

            divisor = (int(len(current_model_dataloader)/100))
            if divisor: #(i.e. divisor > 0, when len(dataloader) > 100)
                if (i+1)%divisor==0:
                    print(f"Done with batch {i+1}/{len(current_model_dataloader)}. Time = {time.time()-start_batch:.2f} sec. Running loss = {epoch_loss/(i+1):.5f}")
            else:
                if (i+1)%(int(len(current_model_dataloader)/10))==0:
                    print(f"Done with batch {i+1}/{len(current_model_dataloader)}. Time = {time.time()-start_batch:.2f} sec. Running loss = {epoch_loss/(i+1):.5f}")
            
        end = time.time() 
        print(f"End of epoch {epoch} | Average loss for epoch = {epoch_loss/len(current_model_dataloader):.5f} | Time for epoch = {end-start:.1f} sec")
        
        if epoch_loss <= lowest_loss: #only save models that have lower loss than previous best
            lowest_loss = epoch_loss
            #Note need to use model.module when doing DataParallel, else current_model_attrs.model needs to be loaded on the same # of GPUs as training
            torch.save(current_model_attrs.model.module.state_dict(), f"{TRAINED_MODEL_SAVEPATH}/{current_model_attrs.savename}{appendation}_TEMP.pt")
            print(f"New lowest loss - model saved @ epoch {epoch}")

        # Measure to prevent explosions in loss from derailing training
        # If loss suddenly gets huge, stop, load last saved model, revert epoch number by 1, go again
        if catch_loss_explosion and (epoch_loss > 100*previous_epoch_loss): 
            print(f"Epoch loss is >100x previous epoch's loss. Halting and loading last saved model")
            # Due to current_model_attrs.model now being in DataParallel, we can't load state dict directly
            # Horrible hack: initialize another identical DefineModelAttributes object, get that model loaded with the weights of the last checkpoint, put it in DataParallel, then hand that model to current_model_attrs.model
            tmp_model_attrs = DefineModelAttributes(current_model_attrs.is_train,
                                                    current_model_attrs.is_patches,
                                                    current_model_attrs.load_into_memory) #other attrs set from savename
            tmp_model_attrs.set_model_attrs_from_savename(f"{current_model_attrs.savename}{appendation}_TEMP")
            tmp_model_attrs.dataset = current_model_attrs.dataset
            tmp_model_attrs.num_channels_in = current_model_attrs.num_channels_in
            tmp_model_attrs.num_channels_out = current_model_attrs.num_channels_out
            tmp_model_attrs.set_model_architecture()
            tmp_model_attrs.set_model_weights(f"{current_model_attrs.savename}{appendation}_TEMP")
            tmp_model_attrs.model = nn.DataParallel(tmp_model_attrs.model, device_ids=[i for i in range(NUM_GPUS_TO_USE)])
            tmp_model_attrs.model.to(device)
            current_model_attrs.model = tmp_model_attrs.model
            consecutive_failure_counter+=1
            epoch = epoch-1
            del tmp_model_attrs 
        else:
            with open(TRAINING_LOG_FILEPATH, "a") as file: 
                file.write(f"End of epoch {epoch} | Average loss for epoch = {epoch_loss/len(current_model_dataloader):.5f} | Time for epoch = {end-start:.1f} sec \n")
            consecutive_failure_counter = 0 #reset
            previous_epoch_loss = epoch_loss #only set this if the new epoch has not exploded; otherwise it'll log the exploded loss so the next epoch will always pass

        if consecutive_failure_counter > 10:
            print(f"Loss has exploded more than 10 consecutive times. Terminating training")
            sys.exit()

        
    
    with open(TRAINING_LOG_FILEPATH, "a") as file: 
        now = dt.datetime.now()
        current_time = now.strftime("%Y-%m-%d %H:%M:%S")
        file.write(f"Training finished | Current time = {current_time} \n")
        
    os.rename(f"{TRAINED_MODEL_SAVEPATH}/{current_model_attrs.savename}{appendation}_TEMP.pt", 
              f"{TRAINED_MODEL_SAVEPATH}/{current_model_attrs.savename}{appendation}.pt") #so if training is interrupted, previously saved model under the same name isn't wiped out
    
    return

########################################################


def get_model_output_at_idx(model_attrs, 
                            model, 
                            pred_var="t2m", 
                            targ_var="t2m", 
                            idx=0, 
                            is_unnormed=True, 
                            device="cuda"
                           ):
    """
    Inputs:
        - model_attrs: DefineModelAttributes object. MUST HAVE .create_dataset() ALREADY CALLED! 
        - model: Pytorch model to use, with weights loaded and device initialized
        - pred_var: string for the predictor variable to get the output of
        - targ_var: string for the target variable to get the output of
        - idx: index to get the output of
        - is_unnormed: if true, returns the unnormed (by mean and stddev) data for pred and targ
        - device: cuda device, default to just "cuda". Might need to change this in calling function, be careful

    Outputs:
        - predictor @ index, UNNORMED if is_unnormed
        - target @ index, UNNORMED if is_unnormed
        - model output @ index, UNNORMED if is_unnormed
        - dt_current as dt.datetime object, for plot title purposes
    """
    
    pred,targ = model_attrs.dataset[idx]
    pred = pred[np.newaxis,:] 
    pred_gpu = torch.from_numpy(pred).cuda(device)
    
    with torch.no_grad():
        model_output = model(pred_gpu.float())
        model_output = model_output.cpu().numpy()
    
    date = model_attrs.dataset.xr_datasets_pred[model_attrs.predictor_vars.index(pred_var)][idx].valid_time.data
    dt_current = dt.datetime.strptime(str(np.datetime_as_string(date, unit='m')), "%Y-%m-%dT%H:%M")
    
    if is_unnormed:
        
        pred = model_attrs.dataset.xr_datasets_pred[model_attrs.predictor_vars.index(pred_var)][idx].data
        targ = model_attrs.dataset.xr_datasets_targ[model_attrs.target_vars.index(targ_var)][idx].data

        model_output = ( model_attrs.dataset.datasets_targ_normed_stddevs[model_attrs.target_vars.index(targ_var)]
                         *model_output[0,model_attrs.target_vars.index(targ_var),:] 
                         + model_attrs.dataset.datasets_targ_normed_means[model_attrs.target_vars.index(targ_var)] )
        
  
    else:
        pred = pred[0,model_attrs.predictor_vars.index(pred_var),:]
        targ = targ[model_attrs.target_vars.index(targ_var),:]

    return pred, targ, model_output, dt_current

########################################################

def get_smartinit_output_at_idx(i, 
                                FORECAST_LEAD_HOURS, 
                                smartinit_directory,
                                smartinit_var_select_dict, 
                                varname_translation_dict, 
                                target_var, 
                                IDX_MIN_LON=250-201,
                                IDX_MIN_LAT=400-1,
                                IMG_SIZE_LON=800,
                                IMG_SIZE_LAT=800,
                                START_DATE=None
                               ):
    """
    Method to open one Smartinit file and return its output for one variable, restricted to whatever spatial domain we define.
    Designed for StatObjectConstructor but can be called from anywhere else that Smartinit output is needed.

    Inputs:
        - i = int of index to select. Should line up with sample_idx indexing from HRRR
        - FORECAST_LEAD_HOURS = int of forecast lead time. Should already have offset START_DATE if START_DATE is not None !!!
        - smartinit_directory = directory of smartinit data which is NOT subset in any way but is named according to the convention in the code below
        - smartinit_var_select_dict = as in StatObjectConstructor
        - varname_translation_dict = as in StatObjectConstructor
        - target_var = string of a valid target variable, e.g. "t2m"
        - IDXs and IMG_SIZEs = define region as usual. Should be the same as whatever model domain being compared against. Default = Western domain (as of 2025-08-26)
            - Problem introduced by use of URMA extended grid for regridded HRRR and URMA: the indices no longer align between that grid and Smartinit's!
            - Even worse, the GRIDS THEMSELVES don't exactly align! 
                - Experimentally determined offset indices for lon(=201) and lat (=1) are used to correct for this, but the grids are still off
            - SHOULD FIX
        - START_DATE = dt.datetime object. Currently (as of 7/29) only have Smartinit data for 2024, so this should be 2023/12/31 23z or later. 
            - CURRENTLY SHOULD NOT BE CHANGED FROM THE DEFAULT! 
            - !!! VERY IMPORTANT: calling function should have START_DATE = dt.datetime([20240101_00z or greater])-dt.timedelta(hours=FORECAST_LEAD_HOURS) !!!

    Outputs:
        - xarray object of the smartinit, sliced down to the variable and domain of interest.
            - Returns xarray object, not just data, so calling function should invoke .data if that's what's desired
    """

    if START_DATE is None: #This should be the default, as this method is written to count hours from the first available Smartinit date, which is (as of 2025-08-26) 2024-01-01 00z
        START_DATE = dt.datetime(2024,1,1,0)-dt.timedelta(hours=FORECAST_LEAD_HOURS)
    
    DATE_STR = dt.date.strftime(START_DATE + dt.timedelta(hours=i), "%Y%m%d")
    file_to_open = f"{smartinit_directory}/hrrr_smartinit_{DATE_STR}_t{str((START_DATE.hour+i)%24).zfill(2)}z_f{str(FORECAST_LEAD_HOURS).zfill(2)}.grib2"
    xr_smartinit = xr.open_dataset(file_to_open,
                                   engine="cfgrib", 
                                   backend_kwargs=smartinit_var_select_dict[varname_translation_dict[target_var]],
                                   decode_timedelta=True)
    xr_smartinit = xr_smartinit[varname_translation_dict[target_var]]
    xr_smartinit = xr_smartinit.isel(y=slice(IDX_MIN_LAT, IDX_MIN_LAT+IMG_SIZE_LAT),
                                     x=slice(IDX_MIN_LON, IDX_MIN_LON+IMG_SIZE_LON))
    
    return xr_smartinit

########################################################

def plot_predictor_output_truth_error(X, 
                                      pred, 
                                      y, 
                                      date_str="DATE", 
                                      title="MODEL_NAME", 
                                      to_save=False, 
                                      save_dir=f"/scratch3/BMC/wrfruc/aschein/UNet_main", 
                                      fig_savename="temp.png", 
                                      error_units="", 
                                      avg_denom=10
                                     ):
    """
    Plots the 1x4 figure for spatial display of [input | prediction | truth | output-truth], given a single hour's worth of data
    Inputs:
        - X = predictor input (i.e. 2.5 km HRRR for our purposes)
        - pred = model output, or whatever else (e.g. Smartinit field)
        - y = truth (i.e. URMA for our purposes)
        - date_str = string of format dt.datetime.strptime(str(np.datetime_as_string(date, unit='s')), "%Y-%m-%dT%H:%M:%S") from get_model_output()
        - title = model name/params/whatever to identify that plot
        - to_save = bool for saving; if True, saves to directory this script is called from (currently this function is not intended for formalized plot saving)
        - save_dir = master save directory
        - fig_savename = string for file savename, if to_save = True. Should include .png
        - error_units = string (including parentheses) for error units, e.g. "(deg C)"
        - avg_denom = how much to scale error plot by. Should be ~10 normally, but for pressurf, should be ~150
    """

    #X,pred,y = input data, prediction, truth respectively, as numpy arrays
    fig, axes = plt.subplots(1,4, figsize=(20,5))
    maxtemp = np.max([np.max(X.squeeze()), np.max(y.squeeze()), np.max(pred.squeeze())])
    mintemp = np.min([np.min(X.squeeze()), np.min(y.squeeze()), np.min(pred.squeeze())])

    avg = (maxtemp-mintemp)/avg_denom #Denominator chosen arbitrarily; adjust if needed
    
    axes[0].imshow(X.squeeze(), cmap="coolwarm", vmin = mintemp, vmax = maxtemp, origin='lower')
    axes[0].set_title(f"Predictor (HRRR 2.5km)")
    axes[0].axis("off")
    axes[1].imshow(pred.squeeze(), cmap="coolwarm", vmin = mintemp, vmax = maxtemp, origin='lower')
    axes[1].set_title(f"Predicted")
    axes[1].axis("off")
    axes[2].imshow(y.squeeze(), cmap="coolwarm", vmin = mintemp, vmax = maxtemp, origin='lower')
    axes[2].set_title(f"Truth (URMA)")
    axes[2].axis("off")
    pos = axes[3].imshow((pred.squeeze() - y.squeeze()), cmap="coolwarm", vmin = -1*avg, vmax = avg, origin='lower') #Note we want the error centered around zero - may need to adjust the bounds.
    axes[3].set_title(f"Prediction - Truth (RMSE = {np.sqrt(np.mean((pred.squeeze() - y.squeeze())**2)):.3f})")
    axes[3].axis("off")

    cbar = fig.colorbar(pos, ax=axes[3], fraction=0.03) #needs to be made more elegant
    cbar.set_label(f'Error {error_units}')
    
    plt.suptitle(f"{title} | Date = {date_str} | Maximum = {maxtemp:.1f} | Minimum = {mintemp:.1f}", va="bottom", fontsize=14)
    plt.tight_layout()

    if to_save:
        plt.savefig(f"{save_dir}/{fig_savename}",dpi=300, bbox_inches="tight")

    plt.show()
    return
