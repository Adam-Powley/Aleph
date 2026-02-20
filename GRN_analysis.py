import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.optimize import curve_fit
import GP_algorithm as gp
from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
import GP_algorithm as gp
import entropy as h


    
def plot_normalized_timeseries(df):
    """
    Plot a timeseries graph of normalized 'N' and 'TNF' against 'RT'.

    Parameters:
        df (DataFrame): Input DataFrame with columns 'N', 'TNF', and 'RT'.
    """
    # Normalize 'N' and 'TNF' columns
    df['N_normalized'] = (df['N'] - df['N'].min()) / (df['N'].max() - df['N'].min())
    df['TNF_normalized'] = (df['TNF'] - df['TNF'].min()) / (df['TNF'].max() - df['TNF'].min())

    # Plot timeseries graph
    plt.figure(figsize=(10, 6))
    plt.plot(df['RT'], df['N_normalized'], label='Normalized N')
    plt.plot(df['RT'], df['TNF_normalized'], label='Normalized TNF')
    plt.xlabel('RT')
    plt.ylabel('Normalized Value')
    plt.title('Normalized Time Series of N and TNF')
    plt.legend()
    plt.grid(True)
    plt.show()


def plot_timeseries(df, filename = ''):
    """
    Plot a timeseries graph of 'N' and 'TNF' against 'RT'.
    
    Parameters:
        df (DataFrame): Input DataFrame with columns 'N', 'TNF', and 'RT'.
    """
    # Plot timeseries graph
    peaks = peak(df)
    plt.figure(figsize=(10, 6))
    plt.plot(df['RT'], df['N'], label='N')
    plt.scatter(peaks['RT'], peaks['N'])
    plt.xlabel('RT')
    plt.ylabel('Value')
    plt.title('Time Series of N and TNF   -' + filename)
    plt.legend()
    plt.grid(True)
    plt.show()


def scatterplot_Ti_vs_iA(df, i):
    """
    Scatter plot of Ti against iA for a specified i.

    Parameters:
    - df (DataFrame): Pandas DataFrame containing the data.
    - i (int): The value of i for which to plot Ti vs iA.

    Returns:
    - None
    """
    # Filter the DataFrame for the specified value of i
    df_filtered = df[df['i'] == i]

    # Scatter plot
    plt.scatter(df_filtered['iA'], df_filtered.iloc[:, 2:])
    plt.xlabel('iA')
    plt.ylabel('Ti')
    plt.title(f'Scatter plot of Ti against iA for i={i}')
    plt.show()
    
def plot_timeseries_for_all_dfs(dfs, save_folder):
    """
    Generate and save time series plots for all DataFrames in the list 'dfs',
    naming the files based on the text file names.

    Parameters:
    - dfs (list): List of Pandas DataFrames.
    - save_folder (str): Folder to save the plots.

    Returns:
    - None
    """
    # Create the save folder if it doesn't exist
    os.makedirs(save_folder, exist_ok=True)

    # Loop through each DataFrame in 'dfs'
    for df in dfs:
        # Extract the part of the file name after "NewNewNoise"
        file_name = df['File'][0].replace(".txt", "")

        # Generate plot
        plot_timeseries(df, file_name)


def peak(df, threshold=0, col='N', per=True, reset_index = True):
    """
    Find peaks in a timeseries dataframe using argrelextrema.

    Parameters:
        df (DataFrame): Input DataFrame with columns 'RT' (time) and 'N' (data).
        threshold (float): Minimum peak height. Peaks with heights below this threshold will be ignored.

    Returns:
        DataFrame: DataFrame containing peaks and their corresponding times.
    """
    N = df[col].tolist()
    # Find peaks using argrelextrema
    peaks_idx, _ = find_peaks(N, 1000)
    
    peaks_values = df[col].iloc[peaks_idx]
    
    # Filter peaks based on threshold
    peaks = df.iloc[peaks_idx][peaks_values > threshold]
    
    if per:
        peaks['per'] = peaks['RT'].diff()
    if reset_index:
        peaks = peaks.reset_index(drop=True)

    return peaks

def peak_dfs(dfs, threshold=0):
    peaks = []
    for df in dfs:
        peaks.append(peak(df))
    return peaks

def peak_inits(dfs, threshold=0):
    pairs = []
    for pair in dfs:
        pairs.append(peak_dfs(pair))
    return pairs
        

def foldf(path):   
    # Directory containing the files
    directory = path
    
    # Load the data into a DataFrame
    # Tis = pd.read_csv(directory + '/TiMat.txt', sep='\t', header=None, names=['iA', 'i', *range(50)])
    
    # sds = pd.read_csv(directory + "/SigMat.txt", sep='\t', header=None)
    
    # Create an empty list to store DataFrames
    dfs = []
    
    # Loop through all files in the directory
    for filename in os.listdir(directory):
        if filename.endswith(".txt"):
            file_path = os.path.join(directory, filename)
    
            # Read the data from the file into a DataFrame
            df = pd.read_csv(file_path, sep='\t', header=None, names=['N', 'TNF', 'RT'])
    
            # Add a new column with the file name
            df['File'] = filename
    
            # Append the DataFrame to the list
            dfs.append(df)
    return dfs
           
def exponential_function(x, a, b):
            return a * np.exp(b * x)

def delta(dfs, cols):
    result_df = pd.DataFrame()  # DataFrame to store the result
    
    # Iterate over the columns in df1
    for col in dfs[1].columns:
        if col == 'RT':
            # If the column is 'RT', simply copy it to the result DataFrame
            result_df[col] = dfs[1][col]
        elif col in cols:
            # If the column is in the list of columns to subtract, subtract it from the corresponding column in df2
            result_df[col] = abs(dfs[1][col] - dfs[0][col])
    return result_df

def fit_exponential_growth(col, index):
    x_data = np.arange(1, index)  # Create x values from 0 to the specified index
    y_data = col[1:index]   # Slice the column data up to the specified index

    try:
    # Fit the exponential function to the data
        popt, pcov = curve_fit(exponential_function, x_data, y_data)
    except (RuntimeError,TypeError):
        return {'score': [[20]]}

    # Store the parameters of the exponential model
    model = {'a': popt[0], 'b': popt[1], 'score': pcov}

    return model


def cont_fit_exp(df, index):
    models = {}  # Dictionary to store exponential models for each column
    
    for col in df.columns:
        x_data = df['RT'][1:index]  # Create x values from 0 to the specified index
        y_data = df[col][1:index]   # Slice the column data up to the specified index

        # Fit the exponential function to the data
        popt, _ = curve_fit(exponential_function, x_data, y_data)

        # Store the parameters of the exponential model
        models[col] = {'a': popt[0], 'b': popt[1]}

    return models

def find_first_smaller_index(data):
    """
    Find the first index where the following value of a common is smaller than that index.

    Parameters:
    data (list): The input list of values.

    Returns:
    int: The index where the following value is smaller, or -1 if not found.
    """
    for i in range(3, len(data) - 1):
        if data[i] > data[i + 1]:
            return i
    return -1  # If no such index is found
        
def delta_plot(dfs, col='N', fit=True):
    ds = delta(dfs, [col])
    best = 1000
    index = find_first_smaller_index(ds[col][:])
    if index != -1:
        model = fit_exponential_growth(ds[col], index)
        if model['score'][0][0] > 10:
            index = -1
    if index == -1:
        index = len(ds)
        model = {'m': np.mean(ds[col]), 'var': np.var(ds[col])}
    
    if len(model) == 0:
        return None

    # Plot the data and the fitted model
    x_data = np.arange(1, index)
    cont_x_data = np.arange(1, index, .01)
    plt.figure(figsize=(10, 6))
    plt.plot(x_data, ds[col][1:index], 'ko', label='Data')
    if fit:
        if 'b' in model.keys():
            plt.plot(cont_x_data, exponential_function(cont_x_data, model['a'], model['b']), 'r-', label='Fitted model')
        else:
            plt.plot(cont_x_data, np.full(len(cont_x_data), model['m']), 'r-', label='Fitted model')
    plt.xlabel('Index')
    plt.ylabel('Delta')
    plt.title(f'Exponential Fit for Diverging {col}')
    plt.legend()
    plt.grid(True)
    plt.show()
    return model
    
def cont_delta_plot(dfs, index = 10, cols=['N']):
    ds = delta(dfs, cols)
    models = cont_fit_exp(ds, index)
    for col in cols:
        # Plot the data and the fitted model
        x_data = ds['RT'].loc[ds['RT'] < index]
        plt.figure(figsize=(10, 6))
        plt.plot(x_data, ds[col].loc[ds['RT'] < index], 'ko', label='Data')
        # plt.plot(x_data, exponential_function(x_data, models[col]['a'], models[col]['b']), 'r-', label='Fitted model')
        plt.xlabel('RT')
        plt.ylabel(col)
        plt.title(f'Delta N over Time')
        plt.legend()
        plt.grid(True)
        plt.show()
    return ds
    

def init_dfs(file):
    # Iterate through each data frame
    dfs = foldf(file)
    grouped_dfs = {}
    for df in dfs:
        # Extract unique file names
        unique_filenames = df['File'].str.split('_', expand=True)[0].unique()
        
        # Group data frames based on the first characters before '_' in file names
        for filename in unique_filenames:
            key = filename.split('_')[0]
            if key not in grouped_dfs:
                grouped_dfs[key] = []
            grouped_dfs[key].append(df[df['File'].str.startswith(filename)])
    
    # Convert the dictionary to a list of lists
    grouped_dfs_list = list(grouped_dfs.values())
    
    return grouped_dfs_list
        
def delta_group_together(many, col='N'):
    deltas = None
    for dfs in many:
        if deltas is None:
            deltas = delta(dfs, [col])
            continue
        deltas = pd.concat([deltas, delta(dfs, [col])], axis=0)
    best = 1000
    index = 10
    for i in range(5, 20):
        if (deltas[col][:i].astype(bool).sum() <= 1):
            continue
        tryfit = fit_exponential_growth(deltas[col], i)
        if not tryfit:
            continue
        if abs(tryfit['cov'][1, 1]) < best:
            best = abs(tryfit['cov'][1, 1])
            model = tryfit
            index = i
    # Plot the data and the fitted model
    x_data = np.arange(1, index)
    cont_x_data = np.arange(1, index, .01)
    plt.figure(figsize=(10, 6))
    plt.plot(x_data, deltas[col][1:index], 'ko', label='Data')
    plt.plot(cont_x_data, exponential_function(cont_x_data, model['a'], model['b']), 'r-', label='Fitted model')
    plt.xlabel('Index')
    plt.ylabel(col)
    plt.title(f'Exponential Fit for {col}')
    plt.legend()
    plt.grid(True)
    plt.show()
    return model
    
def many_deltas(dfss, col='N'):
    rates = []
    means = []
    for dfs in dfss:
        model = delta_plot(dfs, col)
        if model is None:
            continue
        elif 'b' in model.keys():
            rates.append(model['b'])
        else:
            means.append(model['m'])
    if rates:
        # Plot the histogram
        plt.hist(rates, bins=20, color='skyblue', edgecolor='black')
    
        # Add labels and title
        plt.xlabel('Growth to Chaos')
        plt.ylabel('Frequency')
        plt.title('Divergence of Initial Conditions: A = 20')
        
        # Show the plot
        plt.show()
    if means:
       # Plot the histogram
        plt.hist(means, bins=20, color='skyblue', edgecolor='black')
    
        # Add labels and title
        plt.xlabel('Average ' + col)
        plt.ylabel('Frequency')
        plt.title('Distribution of Order: A = 20')
        
        # Show the plot
        plt.show() 
        
        
def lyupipe(file):
    dfs = init_dfs(file)
    peaks = peak_inits(dfs)
    many_deltas(peaks)
    return peaks

def exp(series):
     return series.apply(lambda x: 0 if x == 0 else np.exp(x))

def dims(dfs, col='N'):
    dims = []
    for i in range(100):
        for j in range(2):
            dims.append(gp.grassberg_procaccia(dfs[i][j], col=col))
    
    # Plot the histogram
    plt.hist(dims, bins=20, color='skyblue', edgecolor='black')

    # Add labels and title
    plt.xlabel('Dimension')
    plt.ylabel('Frequency')
    plt.title('Correlation Dimension')
    
    # Show the plot
    plt.show() 

def plot_N_per(df):
    plt.scatter(df['N'], df['per'])
    plt.xlabel('N')
    plt.ylabel('per')
    plt.title('N vs per')
    plt.show() 

def df_comb(dfs, cols = ['N', 'per', 'File']):
    out = pd.DataFrame(columns=cols)
    for l in dfs:
        
        for df in l:
            
            out = pd.concat([out, df[cols]])
    return out

def symbolize(dfs):
    return fit_cluster(df_comb(dfs))

def symbolize2(dfs):
    return fit_cluster2(df_comb(dfs))
    
def fit_cluster(df):
    scaler = StandardScaler()
    df = df.dropna()
    x = scaler.fit_transform(df[['N', 'per']])
    # df = np.array(df.dropna())
    num_clusters = 7
    kmeans = DBSCAN(eps=.1, min_samples=5)
    kmeans.fit(x)
    labels = kmeans.labels_
    # Plot the data points colored by cluster
    plt.figure(figsize=(8, 6))
    for i in range(len(np.unique(labels))):
        try:
            cluster_data = scaler.inverse_transform(x[labels == i])
        except ValueError:
            continue
        plt.scatter(cluster_data[:, 0], cluster_data[:, 1], label=f'Cluster {i+1}')
        
    
    plt.title('Clustering with DBSCAN')
    plt.xlabel('N')
    plt.ylabel('per')
    plt.legend()
    plt.grid(True)
    plt.show()
    columns = list(df.columns).append('sym')
    return pd.DataFrame(np.column_stack((df, np.array([chr(ord('A') + x) for x in labels]))), columns=['N', 'per', 'File', 'sym'])

def fit_cluster2(df):
    scaler = StandardScaler()
    df = df.dropna()
    x = scaler.fit_transform(df[['N', 'per']])
    num_clusters = 7
    kmeans = DBSCAN(eps=.1, min_samples=5)
    kmeans.fit(x)
    labels = kmeans.labels_

    # Get unique values in the 'File' column
    unique_files = df['File'].unique()
    print(unique_files)

    # Create a color map for the unique values
    color_map = {file_name: plt.cm.get_cmap('tab10')(i) for i, file_name in enumerate(unique_files)}

    # Plot the data points colored by cluster
    plt.figure(figsize=(8, 6))
    for label in np.unique(labels):
        cluster_data = scaler.inverse_transform(x[labels == label])
        file_name = df.loc[labels == label, 'File'].iloc[0]  # Get the unique file name for this cluster
        print(file_name)
        color = color_map[file_name]  # Get the color corresponding to the file name
        plt.scatter(cluster_data[:, 0], cluster_data[:, 1], label=f'Cluster {label+1}', c=color)

    plt.title('Stripes Clustering with DBSCAN')
    plt.xlabel('N')
    plt.ylabel('per')
    plt.legend()
    plt.grid(True)
    plt.show()

def fractal(dfs):
    dims = []
    for ds in dfs:
        for df in ds:
            dim = gp.grassberg_procaccia(df)
            dims.append(dim)
    # Plot the histogram
    plt.hist(dims, bins=20, color='skyblue', edgecolor='black')

    # Add labels and title
    plt.axvline(x=np.mean(dims), color='r', linestyle='--', label='Mean')
    
    plt.xlabel('Dimension')
    plt.ylabel('Frequency')
    plt.title('Correlation Dimension Distribution: A = 20')
    
    # Show the plot
    plt.show() 
    return np.mean(dim)

def amp_gp(dfs):
    amps = []
    for df in dfs:
        amp = fractal(df)
        amps.append(amp)
    
    plt.bar(['0', '5', '10', '15', '20'], amps)

    # Add labels and title
    plt.xlabel('Driving Amplitude')
    plt.ylabel('Correlation Dimension')
    plt.title('Corelation Dimension over driving amplitude')

    # Show the plot
    plt.show()
    
def amp_entropy(dfs):
    amps = []
    i = True
    for df in dfs:
        peaks = peak_inits(df)
        syms = symbolize(peaks)
        ds = syms.groupby('File')
        ents = []
        for file, d in ds:
            if i:
                print(d['sym'])
                i = False
            ent = h.series_entropy(d['sym'])
            ents.append(ent)
        amps.append(np.mean(ents))
    
    plt.bar(['0', '5', '10', '15', '20'], amps)

    # Add labels and title
    plt.xlabel('Driving Amplitude')
    plt.ylabel('Entropy')
    plt.title('Entropy over Driving Amplitude')

    # Show the plot
    plt.show()
    
def amp_Shannon(dfs):
    amps = []
    for df in dfs:
        peaks = peak_inits(df)
        syms = symbolize(peaks)
        ent = h.Shannon(h.entropy_combinations(syms['sym']))
        amps.append(ent)
    
    plt.bar(['0', '5', '10', '15', '20'], amps)

    # Add labels and title
    plt.xlabel('Driving Amplitude')
    plt.ylabel('Entropy')
    plt.title('Entropy over Driving Amplitude')

    # Show the plot
    plt.show()

def amp_topo(dfs):
    amps = []
    for df in dfs:
        peaks = peak_inits(df)
        syms = symbolize(peaks)
        ent = h.topo(syms['sym'])
        amps.append(ent)
    
    plt.bar(['0', '5', '10', '15', '20'], amps)

    # Add labels and title
    plt.xlabel('Driving Amplitude')
    plt.ylabel('Entropy')
    plt.title('Entropy over Driving Amplitude')

    # Show the plot
    plt.show()


































