from collections.abc import Iterable, Iterator 
import pickle
from cs336_basics.BPE import process_chunk
import regex as re

if __name__ == '__main__':
    with open("vocab.pkl", "rb") as f:
        vocab = pickle.load(f)

    with open("merges.pkl", "rb") as f:
        merges = pickle.load(f)



class Tokenizer():
    def __init__(self, vocab:dict, merges, special_tokens=None):
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens
        if special_tokens:
            temp = list(special_tokens)
            while temp:
                add =temp.pop(0).encode()
                if  add in vocab.values():
                    pass
                else:
                    self.vocab[len(self.vocab)] = add


    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens: list[str] | None = None):
        with open(vocab_filepath, "rb") as f:
            vocab = pickle.load(f)

        with open(merges_filepath, "rb") as f:
            merges = pickle.load(f)
        return cls(vocab, merges, special_tokens)


    def encode(self, text: str) -> list[int]:
        pre = []
        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        if self.special_tokens:
            order = sorted(self.special_tokens, key=len, reverse=True)
            PAT1 = r"""|""".join(re.escape(token) for token in order)
            chunk = re.split(f"({PAT1})", text)
        else:
            chunk = [text]

        for part in chunk:
            if self.special_tokens:
                if part in self.special_tokens:
                    pre.append(part)
                    continue

            for word in re.finditer(PAT, part):
                temp = list()
                for long_byte in word.group():
                    for single_byte in long_byte.encode():
                        temp.append(bytes([single_byte]))
                pre.append(temp)
        

        token_to_id = {v: k for k, v in self.vocab.items()}
        num = []
        
        for w in pre:
            if self.special_tokens:
                if w in self.special_tokens:
                    num.append(token_to_id[w.encode()])
                    continue

            for tr in self.merges:
                if len(w) <= 1:
                    break
                i = 0
                while i < len(w) -1:
                    if (w[i], w[i+1]) == tr:
                        w[i:i+2] = [w[i] + w[i+1]]
                    i += 1
            num.extend(token_to_id[i] for i in w)
       
        return num
                
    def encode_iterable(self, iterable:Iterable[str]) -> Iterator[int]:
        for text in iterable:
           yield from self.encode(text)


    def decode(self, ids: list[int]) -> str:
        text = b""
        for i in ids:
            text += self.vocab[i]
        text = text.decode(errors="replace")
               
        return text

            



            
            
        

        



        