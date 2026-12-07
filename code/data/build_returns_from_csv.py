import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# df_raw = pd.read_csv('SP500_data2511.csv', low_memory=False)
#
# close_df = df_raw.filter(like='Close')
# new_cols = close_df.iloc[0].tolist()
#
# close_df.columns = new_cols
#
# df = close_df.iloc[2:].reset_index(drop=True)
#
# df = df.apply(pd.to_numeric, errors='coerce')
# print(df.head())
#
# returns = pd.DataFrame()
#
# for col in df.columns:
#     s = df[col].astype(float)
#     returns[col] = s.pct_change()
#
# for col in returns.columns:
#     r = returns[col].dropna()
#     filename = f"{col}_returns.txt"
#     r.to_csv(filename, index=False, header=False)

stocks = ["AAPL"]
s = []
stocks_returns = [f'{stck}_returns.txt' for stck in stocks]
for stck_rtrn in stocks_returns:
    numbers = []
    with open(stck_rtrn, 'r') as file:
        for line in file:
            numbers.append(float(line.strip()))
    s.append(np.array(numbers))
    # print(f"Processing {stck_rtrn}, with {len(numbers)} stock returns")
s = np.column_stack(s)

cumulative_returns = [1]
for t in range(len(s)):
    cumulative_returns.append((cumulative_returns[-1] * (1 + s[t])).astype(float))

plt.gca().set_facecolor("white")
plt.grid(True, which="both", linestyle=":", linewidth=0.7, color="lightgray", alpha=0.7)
plt.plot(cumulative_returns, color="black")
plt.xlabel('time')
plt.ylabel('cumulative returns')
plt.show()
