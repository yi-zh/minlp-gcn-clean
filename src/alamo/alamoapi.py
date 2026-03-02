import pandas as pd
import numpy as np

class AlamoModel:
    def __init__(self, model):
        self.model = model

    def predict(self, x):
        if isinstance(x, pd.DataFrame):
            this_x = np.array(x)
        else:
            this_x = x
        y = []
        for x_row in this_x:
            y.append(self.model(*x_row))
        return self.normalize(y)

    '''
    Directly return the function value as probability
    '''
    def predict_proba(self, x):
        return self.predict(x)

    def normalize(self, x):
        min_x = min(x)
        max_x = max(x)

        if min_x == max_x:
            x_normalized = [0.0] * len(x)
        else:
            x_normalized = [(xi - min_x) / (max_x - min_x) for xi in x]
        return x_normalized
