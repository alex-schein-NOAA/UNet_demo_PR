
from FunctionsAndClasses.HEADER_torch import *
from FunctionsAndClasses.HEADER_utilities import *
from FunctionsAndClasses.HEADER_FunctionsAndClasses import *

C = CONSTANTS()

##############################

BATCH_SIZE = 292
NUM_EPOCHS = 100

TRAINING_LOG_FILEPATH = f"{C.DIR_UNET_MAIN}/training_log_BS{BATCH_SIZE}_NE{NUM_EPOCHS}.txt"

##############################

current_model_attrs = DefineModelAttributes(is_train=True,
                                            is_patches=True,
                                            with_terrains=['diff'],
                                            predictor_vars=['t2m'],
                                            target_vars=['t2m'],
                                            BATCH_SIZE=BATCH_SIZE,
                                            NUM_EPOCHS=NUM_EPOCHS)

current_model_attrs.create_dataset()
current_model_attrs.set_model_architecture()

TrainOneModel(current_model_attrs, 
              NUM_GPUS_TO_USE=2,
              NUM_WORKERS=10,
              TRAINING_LOG_FILEPATH=TRAINING_LOG_FILEPATH, 
              TRAINED_MODEL_SAVEPATH=C.DIR_TRAINED_MODELS)
