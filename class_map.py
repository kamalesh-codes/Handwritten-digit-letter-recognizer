import torch

emnist_bymerge_labels = {
    0: '0',
    1: '1',
    2: '2',
    3: '3',
    4: '4',
    5: '5',
    6: '6',
    7: '7',
    8: '8',
    9: '9',
    10: 'A',
    11: 'B',
    12: 'C/c',
    13: 'D/d',
    14: 'E/e',
    15: 'F/f',
    16: 'G/g',
    17: 'H/h',
    18: 'I/i',
    19: 'J/j',
    20: 'K/k',
    21: 'L/l',
    22: 'M/m',
    23: 'N/n',
    24: 'O/o',
    25: 'P/p',
    26: 'Q/q',
    27: 'R/r',
    28: 'S/s',
    29: 'T/t',
    30: 'U/u',
    31: 'V/v',
    32: 'W/w',
    33: 'X/x',
    34: 'Y/y',
    35: 'Z/z',
    36: 'a',
    37: 'b',
    38: 'd',
    39: 'e',
    40: 'f',
    41: 'g',
    42: 'h',
    43: 'n',
    44: 'q',
    45: 'r',
    46: 't'
}

def map(keys):
    values = [0]*len(keys)
    for value,key in enumerate(keys):
        values[value] = emnist_bymerge_labels[key.item()]
    return values
