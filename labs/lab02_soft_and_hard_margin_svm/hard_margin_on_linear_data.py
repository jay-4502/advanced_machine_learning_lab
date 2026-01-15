import numpy as np
import pandas as pd
from generate_data import generate_linear_data_hard
from visual import hard_linear_data_plot

def main():
    X,y,w,b,svm_hard=generate_linear_data_hard()
    hard_linear_data_plot(X,y,w,b,svm_hard)

if __name__=="__main__":
    main()



