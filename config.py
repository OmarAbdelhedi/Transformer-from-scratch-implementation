from pathlib import Path
def get_config():
    config={
        'batch_size':8,
        'num_epochs':10,
        'd_model':512,
        'lr':0.0001,
        'd_model':512,
        'seq_len':350,
        'lang_src':'eng',
        'lang_tgt':'it',
        'model_folder' : 'weights',
        'model_basename' : 'tmodel_',
        'preload' : None,
        'tokenizer_file' : 'tokenizer_{0}.json',
        'experiment_name' : 'runs/tmodel'
    }
    
    return config
def get_weights_file_path(config,epoch:str):
    model_folder = config['model_folder']
    model_basename = config['model_basename']
    model_filename = f"{model_basename}{epoch}.pt"
    return str(Path(".")/model_folder/model_filename)
    
