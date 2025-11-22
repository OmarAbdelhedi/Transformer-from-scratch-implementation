import torch
import torch.nn as nn
import math
class InputEmbedding(nn.Module):
    
    def __init__(self, d_model : int, vocab_size : int):
        super.__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, d_model)
    def forward(self, x ):
        return  self.embedding(x) * math.sqrt(self.d_model)
class PositionalEncoding(nn.Module):
    
    def __init__(self, d_model : int, seq_len : int,dropout:float)-> None:
        self.d_model = d_model
        self.seq_len = seq_len
        self.dropout = nn.Dropout(dropout)
        #Create a matrix of shape (seq_len, d_model) to hold the positional encodings
        pe = torch.zeros(seq_len, d_model)
        #Create a vector of positions from 0 to seq_len-1
        position = torch.arange(0, seq_len,dtype=torch.float).unsqueeze(1) # unsqueeze to make it (seq_len, 1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        # Apply the sine function to even indices in the array; 2i
        pe[:, 0::2] = torch.sin(position * div_term)
        # Apply the cosine function to odd indices in the array; 2i+1
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0) # unsqueeze to make it (1, seq_len, d_model)
        
        # the buffer is used to register a tensor as part of the module's state, but not as a parameter
        
        self.register_buffer('pe', pe) # register_buffer to make sure pe is not a model parameter but is saved in the state_dict
    def forward(self, x ):
        x = x + (self.pe[:, :x.size(1), :]).requires_grad(False) # add positional encoding to input
        return self.dropout(x) 

class LayerNormalization(nn.Module):
    
    def __init__(self,eps:float=1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.alpha = nn.Parameter(torch.ones(1)) # nn.Parameter to make alpha a learnable parameter
        self.bias = nn.Parameter(torch.zeros(1)) # nn.Parameter to make bias a learnable parameter
    def forward(self, x ):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.alpha * (x - mean) / (std + self.eps) + self.bias
    
class FeedForwardBlock(nn.Module):
    
    def __init__(self, d_model:int, d_ff:int, dropout:float)-> None:
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff) #W1 and b1
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff, d_model) #W2 and b2
        self.relu = nn.ReLU()
        
    def forward(self, x ):
        # Feed forward network: FFN(x) = max(0, xW1 + b1)W2 + b2
        # (batch_size,seq_len,d_model) -> (batch_size,seq_len,d_ff) -> (batch_size,seq_len,d_model)
        return self.linear2(self.dropout(self.relu(self.linear1(x))))
class MultiHeadAttention(nn.Module):
    
    def __init__(self,d_model:int, h:int,dropout:float)->None: 
        super().__init__()
        self.h = h
        assert d_model % h == 0, "d_model must be divisible by h"
        self.d_k = d_model // h
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model) 
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        
    @staticmethod
    def attention(query, key, value, mask, dropout=nn.Dropout):
        d_k = query.size(-1)
        
        # (batch_size, h, seq_len, d_k) @ (batch_size, h, d_k, seq_len) -> (batch_size, h, seq_len, seq_len)
        attention_scores = (query @ key.transpose(-2, -1)) / math.sqrt(d_k)  # Scaled dot-product
        if mask is not None:
            attention_scores = attention_scores.masked_fill(mask == 0, -1e9)
        attention_scores = torch.softmax(attention_scores, dim=-1) # batch_size, h, seq_len, seq_len
        if dropout is not None:
            attention_scores = dropout(attention_scores)
        return attention_scores @ value, attention_scores  # (batch_size, h, seq_len, d_k), (batch_size, h, seq_len, seq_len)
    
    def forward(self,q, k, v,mask):
        query = self.w_q(q)  # (batch_size, seq_len, d_model)-> (batch_size, seq_len, d_model)
        value = self.w_v(v) # (batch_size, seq_len, d_model)-> (batch_size, seq_len, d_model)
        key = self.w_k(k)   # (batch_size, seq_len, d_model)-> (batch_size, seq_len, d_model)
        
        #(batch_size, seq_len, d_model) -> (batch_size, seq_len, h, d_k) -> (batch_size, h, seq_len, d_k)
        query = query.view(query.shape[0],query.shape[1],self.h,self.d_k).transpose(1,2)
        key = key.view(key.shape[0],key.shape[1],self.h,self.d_k).transpose(1,2)
        value = value.view(value.shape[0],value.shape[1],self.h,self.d_k).transpose(1,2)
        
        x,self.attention_scores = MultiHeadAttention.attention(query, key, value, mask, self.dropout)
        
        # (batch_size, h, seq_len, d_k) -> (batch_size, seq_len, h, d_k) -> (batch_size, seq_len, d_model)
        x=x.transpose(1,2).contiguous().view(x.shape[0],-1,self.h*self.d_k)
        return self.w_o(x)  # (batch_size, seq_len, d_model) 
class ResidualConnection(nn.Module):
    
    def __init__(self,dropout:float)-> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = LayerNormalization()
    def forward(self, x, sublayer):
        return x + self.dropout(sublayer(self.norm(x)))
class EncoderBlock(nn.Module):
    
    def __init__(self,self_attention_block: MultiHeadAttention,feed_forward_block:FeedForwardBlock,dropout:float)-> None:
        super().__init__()
        self.self_attention_block = self_attention_block
        self.feed_forward_block = feed_forward_block
        self.residual_connections = nn.ModuleList([ResidualConnection(dropout) for _ in range(2)])
    def forward(self, x, src_mask):
        x = self.residual_connections[0](x, lambda x: self.self_attention_block(x, x, x, src_mask))
        x = self.residual_connections[1](x, self.feed_forward_block)
        return x
class Encoder(nn.Module):
    def __init__(self,layers : nn.ModuleList)-> None:
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization()
    def forward(self, x, mask):
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)
class DecoderBlock(nn.Module):
    
    def __init__(self,self_attention_block: MultiHeadAttention,cross_attention_block:MultiHeadAttention,feed_forward_block:FeedForwardBlock,dropout:float ) -> None:
        super().__init__()
        self.self_attention_block = self_attention_block
        self.cross_attention_block = cross_attention_block      
        self.feed_forward_block = feed_forward_block
        self.residual_connections = nn.ModuleList([ResidualConnection(dropout) for _ in range(3)])
        
    def forward(self, x, encoder_output, src_mask, tgt_mask):
        x = self.residual_connections[0](x, lambda x: self.self_attention_block(x, x, x, tgt_mask))
        x = self.residual_connections[1](x, lambda x: self.cross_attention_block(x, encoder_output, encoder_output, src_mask))
        x = self.residual_connections[2](x, self.feed_forward_block)
        return x
class Decoder(nn.Module):
    def __init__(self,layers : nn.ModuleList)-> None:
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization()
    def forward(self, x, encoder_output, src_mask, tgt_mask):
        for layer in self.layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)
        return self.norm(x)
class ProjectionLayer(nn.Module):
    
    def __init__(self,d_model:int, vocab_size:int)-> None:
        super().__init__()
        self.proj  = nn.Linear(d_model, vocab_size)
    def forward(self, x ):
        return torch.log_softmax(self.proj(x), dim=-1)
class Transformer(nn.Module):
    
    def __init__(self,encoder:Encoder,decoder:Decoder,src_embed:InputEmbedding,tgt_embed:InputEmbedding,src_pos:PositionalEncoding,tgt_pos:PositionalEncoding,projection_layer:ProjectionLayer)-> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed
        self.src_pos = src_pos
        self.tgt_pos = tgt_pos
        self.projection_layer = projection_layer
    def encode(self,src,src_mask):
        src = self.src_embed(src)
        src = self.src_pos(src)
        return self.encoder(src, src_mask)
    def decode(self,encoder_output,src_mask,tgt,tgt_mask):
        tgt = self.tgt_embed(tgt)
        tgt = self.tgt_pos(tgt)
        return self.decoder(tgt, encoder_output, src_mask, tgt_mask)
    def project(self,x):
        return self.projection_layer(x)
def build_transformer(src_vocab_size:int, tgt_vocab_size:int, src_seq_len : int,tgt_sec_len:int,d_model:int=512, d_ff:int=2048, h:int=8, N:int=6, dropout:float=0.1)-> Transformer:
        # Build the embedding layers
        src_embed = InputEmbedding(d_model, src_vocab_size)
        tgt_embed = InputEmbedding(d_model, tgt_vocab_size) 
        # Build the positional encoding layers
        src_pos = PositionalEncoding(d_model, src_seq_len, dropout) 
        tgt_pos = PositionalEncoding(d_model, tgt_sec_len, dropout)
        
        # Build the encoder blocks
        encoder_blocks=[]
        for _ in range(N):
            encoder_self_attention_block = MultiHeadAttention(d_model, h, dropout)
            feed_forward_block = FeedForwardBlock(d_model, d_ff, dropout)
            encoder_blocks.append(EncoderBlock(encoder_self_attention_block, feed_forward_block, dropout))
        # Build the decoder blocks
        decoder_blocks=[]
        for _ in range(N):
            decoder_self_attention_block = MultiHeadAttention(d_model, h, dropout)
            cross_attention_block = MultiHeadAttention(d_model, h, dropout)
            feed_forward_block = FeedForwardBlock(d_model, d_ff, dropout)
            decoder_blocks.append(DecoderBlock(decoder_self_attention_block, cross_attention_block, feed_forward_block, dropout))
        # Build the encoder and decoder
        encoder = Encoder(nn.ModuleList(encoder_blocks))
        decoder = Decoder(nn.ModuleList(decoder_blocks))
        # Build the projection layer
        projection_layer = ProjectionLayer(d_model, tgt_vocab_size)
        transoformer = Transformer(encoder, decoder, src_embed, tgt_embed, src_pos, tgt_pos, projection_layer)
        #initialize the parameters
        for p in transoformer.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        
        return transoformer