import pandas as pd

def load_data(path):
    df = pd.read_excel("data/csk_vs_rcb_feature_engineered.xlsx")
    return df