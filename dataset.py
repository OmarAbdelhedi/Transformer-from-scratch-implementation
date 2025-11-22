import torch
import torch.nn as nn
from torch.utils.data import Dataset

def causal_mask(size):
    mask = torch.triu(torch.ones(1,size,size), diagonal=1).type(torch.int)
    return mask == 0
class BilingualDataset(Dataset):
    def __init__(self, tokenizer_src, tokenizer_tgt, ds, lang_src, lang_tgt, seq_len):
        super().__init__()
        self.tokenizer_src = tokenizer_src
        self.tokenizer_tgt = tokenizer_tgt
        self.ds = ds
        self.lang_src = lang_src
        self.lang_tgt = lang_tgt
        self.seq_len = seq_len
        self.sos_token = torch.Tensor(
            [tokenizer_src.token_to_id("[SOS]")], dtype=torch.int64
        )
        self.eos_token = torch.Tensor(
            [tokenizer_src.token_to_id("[EOS]")], dtype=torch.int64
        )
        self.pad_token = torch.Tensor(
            [tokenizer_src.token_to_id("[PAD]")], dtype=torch.int64
        )

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        src_target_pair = self.ds[idx]
        src_text = src_target_pair["translation"][self.lang_src]
        tgt_text = src_target_pair["translation"][self.lang_tgt]

        enc_inputs_tokens = self.tokenizer_src.encode(src_text).ids
        dec_inputs_tokens = self.tokenizer_tgt.encode(tgt_text).ids

        enc_num_padding_tokens = self.seq_len - len(enc_inputs_tokens) - 2
        dec_num_padding_tokens = self.seq_len - len(dec_inputs_tokens) - 1
        if enc_num_padding_tokens < 0 or dec_num_padding_tokens < 0:
            raise ValueError(
                f"Sequence length {self.seq_len} is too small for the given input.!! Sentence is too long"
            )
        # add SOS and EOS tokens
        encoder_input = torch.cat(
            [
                self.sos_token,
                torch.Tensor(enc_inputs_tokens, dtype=torch.int64),
                self.eos_token,
                torch.tensor(
                    [self.pad_token] * enc_num_padding_tokens, dtype=torch.int64
                ),
            ],
            dim=0,
        )
        # add SOS token at the beginning and PAD tokens at the end
        decoder_input = torch.cat(
            [
                self.sos_token,
                torch.Tensor(dec_inputs_tokens, dtype=torch.int64),
                torch.tensor(
                    [self.pad_token] * dec_num_padding_tokens, dtype=torch.int64
                ),
            ],
            dim=0,
        )
        #add EOS token at the end and PAD tokens at the end
        label = torch.cat(
            [
                torch.Tensor(dec_inputs_tokens, dtype=torch.int64),
                self.eos_token,
                torch.tensor(
                    [self.pad_token] * dec_num_padding_tokens, dtype=torch.int64
                ),
            ],
            dim=0,
        )
        assert encoder_input.size(0) == self.seq_len
        assert decoder_input.size(0) == self.seq_len
        assert label.size(0) == self.seq_len
        
        return {
            "encoder_input": encoder_input,
            "decoder_input": decoder_input,
            "encoder_mask" : (encoder_input != self.pad_token).unsqueeze(0).unsqueeze(0).int(),# first sqaueeze for seq dimension , second for batch dim (1,seq_len,seq_len)
            #decoder mask is a causal mask combined with padding mask 
            "decoder_mask" : (decoder_input != self.pad_token).unsqueeze(0).unsqueeze(0).int() & causal_mask(decoder_input.size(0)),
            "label": label,
            "src_text": src_text,
            "tgt_text": tgt_text,
            }

