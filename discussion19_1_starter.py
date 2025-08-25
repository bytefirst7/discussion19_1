from surprise import Dataset, Reader, SVD, NMF, KNNBasic, SlopeOne, CoClustering
from surprise.model_selection import cross_validate
import pandas as pd
import time
import numpy as np

df = pd.read_csv("data/ratings.csv")

df.columns = df.columns.str.strip().str.lower()
df['rating'] = pd.to_numeric(df['rating'], errors='coerce')
df = df.dropna(subset=['rating'])

df = df.sample(frac=0.1, random_state=42)
reader = Reader(rating_scale=(df['rating'].min(), df['rating'].max()))
data = Dataset.load_from_df(df[['user_id', 'movie_id', 'rating']], reader)

algorithms = {
    'KNNBasic': KNNBasic(),
    'SVD': SVD(),
    'NMF': NMF(),
    'SlopeOne': SlopeOne(),
    'CoClustering': CoClustering()
}

results = {}

for name, algo in algorithms.items():
    start = time.time()
    cv_results = cross_validate(algo, data, measures=['RMSE'], cv=5, verbose=False)
    end = time.time()
    rmse_mean = np.mean(cv_results['test_rmse'])
    mse_mean = rmse_mean ** 2

    results[name] = {
        'MSE': round(mse_mean, 4),
        'Fit Time (seconds)': end - start
    }

print("Mean Squared Error (MSE) by Algorithm:")
results_df = pd.DataFrame(results).T.sort_values(by='MSE')
print(results_df)

