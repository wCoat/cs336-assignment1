import torch
import einops
from torch import nn
import math

class Liner(nn.Module):
    """y = Wx"""
    def __init__(self, in_feature:int, out_feature:int, device=None, dtype=None):
        super().__init__()
        self._in_feature = in_feature
        self._out_feature = out_feature
        self._device = device
        self._dtype = dtype
        self.W = torch.empty(self._out_feature, self._in_feature, device=self._device, dtype=self._dtype)
        self._std = math.sqrt(2/(self._in_feature + self._out_feature))
        self.W = torch.nn.Parameter(torch.nn.init.trunc_normal_(self.W, 0, self._std, -3*self._std, 3*self._std))
        
    def forward(self, x:torch.Tensor) -> torch.Tensor:
        
        res = einops.einsum(x, self.W, "... in_feature, out_feature in_feature  -> ... out_feature")

        return res

    
class Embedding(nn.Module):
    def __init__(self, num_embeddings:int, embedding_dim:int, device:torch.device | None = None, dtype:torch.dtype | None = None):
        super().__init__()
        self._num_embeddings = num_embeddings
        self._embedding_dim = embedding_dim
        self._device = device
        self._dtype = dtype
        self._embedding_vocab = torch.empty(self._num_embeddings, self._embedding_dim, device=self._device, dtype=self._dtype)
        self._embedding_vocab = torch.nn.Parameter(torch.nn.init.trunc_normal_(self._embedding_vocab, 0, 1, -3, 3))


    def forward(self, token_ids:torch.Tensor) -> torch.Tensor:
        return self._embedding_vocab[token_ids]
        # res = torch.empty(token_ids.shape[0], token_ids.shape[1], self._embedding_dim)

        # for batch in range(token_ids.shape[0]):
        #     colum = 0
        #     for tokenid in token_ids[batch]:
        #         res[batch][colum] = self._embedding_vocab[tokenid]    
        #         colum += 1
        # return res
        


class RMSNorm(nn.Module):
    def __init__(self, d_model:int, eps:float = 1e-5, device:torch.device | None = None, dtype:torch.dtype | None = None):
        super().__init__()
        self._d_mode = d_model
        self._eps = eps
        self._device = device
        self._dtype = dtype
        self._gi = torch.ones(d_model)
        self._gi = torch.nn.Parameter(self._gi)  

        
    def forward(self, x:torch.Tensor):
        in_dtype = x.dtype
        x = x.to(torch.float32)
        y = einops.reduce(x**2, "b seq d -> b seq 1", "mean")
        rmsa = torch.sqrt(y + self._eps)
        res = x / rmsa * self._gi
        res = res.to(in_dtype)
        return res
    

class SwiGLU(nn.Module):
    def __init__(self,d_model, d_ff):
        super().__init__()
        self.w1 = Liner(in_feature = d_model, out_feature = d_ff)
        self.w2 = Liner(in_feature = d_ff, out_feature = d_model)
        self.w3 = Liner(in_feature = d_model, out_feature = d_ff)

    def SiLU(self, x:torch.Tensor):
        return x * torch.sigmoid(x)

    def forward(self, x:torch.Tensor):
        """w2(SiLU(w1x)*w3x)"""
        y1 = self.w1(x)#batch seq dff
        y1 = self.SiLU(y1)

        y2 = self.w3(x)
        y3 = y1 * y2

        y = self.w2(y3)
        return y

class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        self._theta = theta
        self._d_k = d_k
        self._max_seq_len = max_seq_len
        self._device = device

        position = torch.arange(self._max_seq_len).float()
        freq = 1 / (self._theta ** (torch.arange(0, self._d_k, 2) / self._d_k))
        angle = einops.einsum(position, freq, "pos, freq -> pos freq")

        cos = torch.cos(angle)
        sin = torch.sin(angle)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)


    
    def forward(self, x:torch.Tensor, token_positions):
        

        q_odd = x[..., 1::2]
        q_even = x[..., ::2]

        a = q_even * self.cos[token_positions] - q_odd * self.sin[token_positions]
        b = q_even * self.sin[token_positions] + q_odd * self.cos[token_positions]

        res = torch.stack([a, b], dim=-1)

        res = einops.rearrange(res, "... pair two -> ... (pair two)")

        return res
            


def softmax(x:torch.Tensor, dim:int):
    pass
    


