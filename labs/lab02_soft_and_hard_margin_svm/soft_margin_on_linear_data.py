import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs
from generate_data import generate_linear_data
from visual import linear_data_plot

def main():
    X,y=generate_linear_data()
    linear_data_plot(X,y)

if __name__=="__main__":
    main()



