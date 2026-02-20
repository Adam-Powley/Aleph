import numpy as np
import antropy as ant
import matplotlib.pyplot as plt
import math
import itertools
import pandas as pd

class Ant:
    def __init__(self, data, symbols):
        self.data = data
        self.symbols = symbols
        self.perm_entropy = None
        self.spectral_entropy = None
        self.svd_entropy = None
        self.app_entropy = None
        self.sample_entropy = None
        self.hjorth_params = None
        self.num_zerocross = None
        self.lziv_complexity = None
        self.petrosian_fd = None
        self.katz_fd = None
        self.higuchi_fd = None
        self.detrended_fluctuation = None

    def compute_entropy(self):
        # Permutation entropy
        self.perm_entropy = ant.perm_entropy(self.data, normalize=True)
        # Spectral entropy
        try:
            self.spectral_entropy = ant.spectral_entropy(self.data, sf=100, method='welch', normalize=True)
        except TypeError:
            print()
        # Singular value decomposition entropy
        self.svd_entropy = ant.svd_entropy(self.data, normalize=True)
        # Approximate entropy
        self.app_entropy = ant.app_entropy(self.data)
        # Sample entropy
        self.sample_entropy = ant.sample_entropy(self.data)
        # Hjorth mobility and complexity
        self.hjorth_params = ant.hjorth_params(self.data)
        # Number of zero-crossings
        self.num_zerocross = ant.num_zerocross(self.data)
        # Lempel-Ziv complexity
        self.lziv_complexity = ant.lziv_complexity(''.join(str(int(i)) for i in np.diff(self.data)), normalize=True)

    def compute_fractal_dimension(self):
        # Petrosian fractal dimension
        self.petrosian_fd = ant.petrosian_fd(self.data)
        # Katz fractal dimension
        self.katz_fd = ant.katz_fd(self.data)
        # Higuchi fractal dimension
        self.higuchi_fd = ant.higuchi_fd(self.data)
        # Detrended fluctuation analysis
        self.detrended_fluctuation = ant.detrended_fluctuation(self.data)
    
    def plot_bar_graph(self):
        labels = ['Permutation entropy', 'Spectral entropy', 'SVD entropy', 'Approximate entropy', 
                  'Sample entropy', 'Hjorth: mobility', 'Hjorth: complexity', 'Number of zero-crossings', 'Lempel-Ziv complexity',
                  'Petrosian fractal dimension', 'Katz fractal dimension', 'Higuchi fractal dimension',
                  'Detrended fluctuation']

        values = [self.perm_entropy, self.spectral_entropy, self.svd_entropy, self.app_entropy,
                  self.sample_entropy, self.hjorth_params[0], self.hjorth_params[1], self.num_zerocross, self.lziv_complexity,
                  self.petrosian_fd, self.katz_fd, self.higuchi_fd, self.detrended_fluctuation]

        # Convert non-numeric values to zero
        values = [0 if isinstance(val, (list, tuple)) else val for val in values]

        plt.figure(figsize=(10, 6))
        plt.barh(labels, values, color='skyblue')
        plt.xlabel('Values')
        plt.title('Bar Graph of Antropy Measures')
        plt.show()

def symbol_frequency(input_series, symbol):
    """
    Compute the frequency of a symbol or sequence of symbols in a sequence of symbols.

    Parameters:
    input_series (str or list): The input sequence of symbols.
    symbol (str): The symbol or sequence of symbols to compute the frequency for.

    Returns:
    float: The frequency of the symbol or sequence of symbols in the input sequence.
    """
    if isinstance(input_series, pd.Series):
        input_string = input_series.astype(str).str.cat()  # Convert Series to string
    elif isinstance(input_series, list):
        input_string = ''.join(map(str, input_series))
    else:
        input_string = str(input_series)
    # Count occurrences of the symbol or sequence of symbols
    count = input_string.count(symbol)
    
    # Compute frequency
    frequency = count / len(input_string)
    
    return frequency


def symbol_entropy(input_series):
    """
    Compute the entropy of a given sequence of symbols.

    Parameters:
    input_series (str or list): The input sequence of symbols.

    Returns:
    float: The entropy of the input sequence.
    """
    # Convert input series to string if it's not already
    input_string = ''.join(map(str, input_series)) if isinstance(input_series, list) else input_series
    
    # Compute entropy
    unique_symbols = set(input_string)
    entropy_value = 0
    for symbol in unique_symbols:
        symbol_prob = symbol_frequency(input_string, symbol)
        entropy_value -= symbol_prob * math.log(symbol_prob)
    
    return entropy_value
def entropy(p):
    if p == 0:
        return 0
    else:
        return -(p * np.log(p))


def entropy_combinations(seq, max_length =5):
    """
    Compute the sum of entropies for all combinations of different length words from an input alphabet.

    Parameters:
    alphabet (list): The input list of symbols (alphabet).
    max_length (int): The maximum length of words to consider.

    Returns:
    list: A list containing the summed total of entropies for each word length.
          The index of the list corresponds to the word length.
    """
    
    alphabet = list(set(seq))
    entropy_totals = [0] * (max_length + 1)  # Initialize list to store entropy totals

    # Generate all combinations of different length words from the alphabet
    for length in range(1, max_length + 1):
        combinations = itertools.product(alphabet, repeat=length)
        for combo in combinations:
            word = ''.join(combo)
            entropy_totals[length] += entropy(symbol_frequency(seq, word))

    return entropy_totals

def Shannon(entropy_totals):
    """
    Plot each length against the entropy total divided by the length.

    Parameters:
    entropy_totals (list): A list containing the summed total of entropies for each word length.

    Returns:
    None
    """
    lengths = range(1, len(entropy_totals))
    entropy_ratios = [total_entropy / length for length, total_entropy in enumerate(entropy_totals) if length != 0]  # Exclude length 0

    plt.plot(lengths, entropy_ratios, marker='o', linestyle='-')
    plt.title('Entropy Total / Length vs. Length')
    plt.xlabel('Length')
    plt.ylabel('Entropy Total / Length')
    plt.grid(True)
    plt.show()
    return entropy_ratios[-1]
    
def count_words_length(seq, alphabet, max_length):
    """
    Calculate the number of words of each length in the sequence.

    Parameters:
    alphabet (list): The input list of symbols (alphabet).
    max_length (int): The maximum length of words to consider.

    Returns:
    list: A list containing the count of words for each word length.
          The index of the list corresponds to the word length.
    """
    word_counts = [0] * (max_length + 1)  # Initialize list to store word counts

    # Generate all combinations of different length words from the alphabet
    for length in range(1, max_length + 1):
        combinations = itertools.product(alphabet, repeat=length)
        word_counts[length] = len([combo for combo in combinations if 
                                   symbol_frequency(seq, ''.join(combo)) > 0])

    return word_counts

def topo(seq, max_length =5):
    """
    Plot the natural log of the count of words with a frequency higher than 0 for each length.

    Parameters:
    alphabet (list): The input list of symbols (alphabet).
    max_length (int): The maximum length of words to consider.

    Returns:
    None
    """
    alphabet = list(set(seq))

    word_counts = count_words_length(seq, alphabet, max_length)
    lengths = range(1, len(word_counts))
    log_counts = [math.log(count) / length for length, count in enumerate(word_counts) if length != 0]

    plt.plot(lengths, log_counts, marker='o', linestyle='-')
    plt.title('Natural Log of Word Count vs. Length')
    plt.xlabel('Length')
    plt.ylabel('Natural Log of Word Count')
    plt.grid(True)
    plt.show()
    return log_counts[-1]
        
def series_entropy(series, decimals = 0):
    p = np.unique(np.round(series, decimals=decimals), return_counts=True)[1] / series.size
    entr = (-p*np.log(p)).sum()
    return entr

    
    
    
    
    
    
    
    