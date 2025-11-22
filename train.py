import torch
import torch.nn as nn
from torch.utils.data import random_split, DataLoader, Dataset

from tqdm import tqdm
from model import build_transformer                     # to delete if you work on ipynb notebook 
from dataset import BilingualDataset, causal_mask
from config import get_config, get_weights_file_path

from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.trainers import WordLevelTrainer
from tokenizers.pre_tokenizers import Whitespace

from pathlib import Path
from torch.utils.tensorboard import SummaryWriter

def get_all_sentences(ds, lang):
    for item in ds:
        yield item['translation'][lang]

def get_or_build_tokenizer(config, ds, lang):
    # config['tokenizer_file'] = '../tokenizers/tokenizer_{0}.json'
    tokenizer_path = Path(config['tokenizer_file'].format(lang))
    if not Path.exists(tokenizer_path):
        tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()

        trainer = WordLevelTrainer(
            special_tokens=["[UNK]", "[PAD]","[SOS]","[EOS]"],min_frequency=2 
        )
        tokenizer.train_from_iterator(get_all_sentences(ds, lang), trainer=trainer)
        tokenizer.save(str(tokenizer_path))
    else:
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
    return tokenizer
def get_ds(config):
    ds_raw  = load_dataset('opus_books',f'{config["lang_src"]}-{config["lang_tgt"]}', split='train')
    # build tokenizers
    Tokenizer_src = get_or_build_tokenizer(config, ds_raw, config['lang_src'])
    Tokenizer_tgt = get_or_build_tokenizer(config, ds_raw, config['lang_tgt'])
    
    #Split dataset
    train_ds_size = int(0.9 * len(ds_raw))
    val_ds_size = len(ds_raw) - train_ds_size
    
    train_ds_raw,val_ds_raw = random_split(ds_raw,[train_ds_size,val_ds_size])
    train_ds = BilingualDataset(ds = train_ds_raw,tokenizer_src=Tokenizer_src,tokenizer_tgt=Tokenizer_tgt,
                                lang_src=config['lang_src'],lang_tgt=config['lang_tgt'],seq_len=config['seq_len'])
    val_ds = BilingualDataset(ds = val_ds_raw,tokenizer_src=Tokenizer_src,tokenizer_tgt=Tokenizer_tgt,
                                lang_src=config['lang_src'],lang_tgt=config['lang_tgt'],seq_len=config['seq_len'])
    max_len_src = 0 
    max_len_tgt = 0
    for item in ds_raw:
        src_ids = Tokenizer_src.encode(item['translation'][config['lang_src']]).ids
        tgt_ids = Tokenizer_tgt.encode(item['translation'][config['lang_tgt']]).ids
        
        max_len_src = max(max_len_src,len(src_ids))
        max_len_tgt = max(max_len_tgt,len(tgt_ids))
    print(f"Max source length : {max_len_src}")
    print(f"Max target length : {max_len_tgt}")
    train_dataloader = DataLoader(train_ds, batch_size=config['batch_size'], shuffle=True)
    val_dataloader = DataLoader(val_ds, batch_size=config['batch_size'], shuffle=True)
    return train_dataloader,val_dataloader ,Tokenizer_src,Tokenizer_tgt
def get_model(config, vocab_size_src, vocab_size_tgt):
    model = build_transformer(
        src_vocab_size=vocab_size_src,
        tgt_vocab_size=vocab_size_tgt,
        src_seq_len=config['seq_len'],
        tgt_seq_len=config['seq_len'],
        d_model=config['d_model'],
    )
    return model
def train_model(config):
    device = torch.device("cuda" if torch.cuda.is_available() else 'cpu')
    print(f"Using device {device}")
    Path(config['model_folder']).mkdir(parents=True, exist_ok=True)
    
    train_dataloader,val_dataloader ,Tokenizer_src,Tokenizer_tgt = get_ds(config)
    model = get_model(config, vocab_size_src=Tokenizer_src.get_vocab_size(),vocab_size_tgt=Tokenizer_tgt.get_vocab_size()).to(device)
    
    #Tensor Board 
    writer = SummaryWriter(config['experiment_name'])
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'],eps=1e-9)
    
    initial_epoch = 0
    global_step = 0
    if config['preload']:
        model_filename = get_weights_file_path(config,config['preload'])
        print(f"Loading weights from {model_filename}")
        state = torch.load(model_filename)
        initial_epoch = state['epoch'] + 1
        optimizer.load_state_dict(state['optimizer_state_dict'])
        global_step = state['global_step']
    loss_fn = nn.CrossEntropyLoss(ignore_index=Tokenizer_src.token_to_id("[PAD]"),label_smoothing=0.1)
    
    for epoch in range(initial_epoch, config['num_epochs']):
        model.train()
        batch_iterator =tqdm(train_dataloader, desc=f"Epoch {epoch:02d}/{config['num_epochs']}")
        for batch in batch_iterator:
            encoder_input = batch['encoder_input'].to(device) # size of (batch_size,seq_len)
            decoder_input = batch['decoder_input'].to(device) # size of (batch_size,seq_len)
            encoder_mask = batch['encoder_mask'].to(device) # size of (B,1,1,seq_len)        hide only padding tokens
            decoder_mask = batch['decoder_mask'].to(device) # size of (B,1,seq_len,seq_len)  hide padding tokens + future tokens
            
            encoder_output = model.encode(encoder_input, encoder_mask)  # size of (batch_size,seq_len,d_model)
            decoder_output = model.decode(encoder_output, encoder_mask,decoder_input, decoder_mask) # size of (batch_size,seq_len,d_model)
            projection_output = model.project(decoder_output) # size of (batch_size,seq_len,tgt_vocab_size)
        