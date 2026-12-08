import regex as re

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
out = re.findall(PAT, "some text that i'll pre-tokenize")

a = ["a", "b", "c"]
b = ["e", "f"]
c = []


a = [("a', 'b"), ("c", "d")]
b = [("a', 'b"), ("c", "d"), ("f", "g")]


a = ["a", 32]
b = [3, 32]
a = b's'
b = b'd'
print(a+b)


