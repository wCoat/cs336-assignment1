from cs336_basics.pretokenization_example import find_chunk_boundaries
import regex as re
from multiprocessing import Pool
from collections import Counter
import pickle

def process_chunk(chunk:str, special_tokens):
    """处理单个块"""
    PAT1 = r"""|""".join(re.escape(token) for token in special_tokens)
    chunk = re.split(PAT1, chunk)
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    pre_bpe = {}
    for part in chunk:
        word = re.finditer(PAT, part)
        for i in word:
            key = []
            single_word = i.group()
            for b in single_word:
                long_byte = b.encode()
                for k in long_byte:
                    key.append(bytes([k]))
            res = tuple(key)
            if res in pre_bpe:
                pre_bpe[res] += 1
            else:
                pre_bpe[res] = 1
    return pre_bpe



def pre_bpe(input_path:str, special_tokens:list[str], num):
    """将单词转换为单字节，"word"->b'w', b'o', b'r' b'd' """
    pre_bpe = {}
    res = Counter()
    chunk = []
    with open(input_path, "rb") as f:
        num_processes = num
        boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")

        # The following is a serial implementation, but you can parallelize this
        # by sending each start/end pair to a set of processes.
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            f.seek(start)
            text = f.read(end - start).decode("utf-8", errors="ignore")
            chunk.append((text, special_tokens))
            # Run pre-tokenization on your chunk and store the counts for each pre-token
        with Pool(processes = num) as pool:
            temp = pool.starmap(process_chunk, chunk)
            for i in temp:
                res += Counter(i)

    pre_bpe = dict(res)
    return pre_bpe


def init_pair(pre_bpe):
    pair = {}
    pair_index = {}
    
    for k,v in pre_bpe.items():    
        word = list(k)
        zip_pair = tuple(zip(word[:-1],word[1:]))#匹配成对
        for p in zip_pair:#放进字典
            if p in pair:
                pair[p] += v
            else:
                pair[p] = v

            if p in pair_index:
                pair_index[p].add(k)
            else:
                pair_index[p] = {k}
    return pair, pair_index




def merge_pair(pre_bpe:dict, pair:dict, pair_index:dict):
    """合并字节并返回"""
    trans = max(pair, key=lambda k: (pair[k], k))
    vocab = trans[0]+trans[1]
    effect_word = list(pair_index[trans])
    update_word = []

    for k in effect_word:
        v = pre_bpe.pop(k)
        word = list(k)

        for p in zip(word[:-1], word[1:]):
            pair[p] -= v
            pair_index[p].discard(k)
            if pair[p] == 0:
                del pair[p]
                del pair_index[p]

        i = 0
        while i < len(word) - 1:
            if (word[i],word[i+1]) == trans:
                word[i:i+2] = [vocab]
            i += 1
        update_word.append((tuple(word), v))

    for k, v in update_word:
        pre_bpe[k] = pre_bpe.get(k, 0) + v

        for p in zip(k[:-1], k[1:]):
            pair[p] = pair.get(p, 0) + v

            if p in pair_index:
                pair_index[p].add(k)
            else:
                pair_index[p] = {k}
    return vocab, pair_index, pair, pre_bpe, trans

        


def BPE(input_path:str, vocab_size:int, special_tokens:list[str]):
    """划分词表"""

    single_bytes = pre_bpe(input_path, special_tokens, 100) 
    pair, pair_index = init_pair(single_bytes)
    merges = []
    vocab = {}

    for i in range(vocab_size - len(special_tokens)):
        if i < 256:
            vocab[i] = bytes([i])
        else:
            v, pair_index, pair, single_bytes, trans = merge_pair(single_bytes, pair, pair_index)
            vocab[i] = v
            merges.append(trans)
    i += 1
    while i < vocab_size:
        
        vocab[i] = bytes(special_tokens[vocab_size - i - 1].encode())
        i += 1
    
    return vocab, merges

if __name__=='__main__':
    vocab, merges = BPE("/home/coat/git_space/cs336/data/TinyStoriesV2-GPT4-train.txt", 10000, ["<|endoftext|>"] )

    with open("vocab.pkl", "wb") as f:
        pickle.dump(vocab, f)

    with open("merges.pkl", "wb") as f:
        pickle.dump(merges, f)

    print("保存成功")