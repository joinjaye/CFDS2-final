import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# === Load data ===
DATA_PATH = os.path.join(os.path.dirname(__file__), "data.csv")
# 确保没有空行或错误读取
try:
    df = pd.read_csv(DATA_PATH)
except:
    # 如果本地没有文件，使用您提供的字符串数据创建（仅供测试）
    from io import StringIO
    csv_data = """N,K,AoS,SoA,Shared,Reduce,WarpAsn,WarpRed
    10000,5,0.22,0.19,0.19,0.16,0.16,0.13
    100000,10,3.55,3.37,3.36,1.43,1.44,3.46
    1000000,20,55.92,61.30,42.44,15.45,15.44,78.04
    10000,5,0.16,0.16,0.16,0.13,0.13,0.12
    100000,10,2.55,2.44,2.43,1.09,1.09,3.16
    1000000,20,38.92,41.95,43.05,15.59,15.58,78.13
    # ... (Add more rows if needed, or rely on file)
    """
    # 实际运行时请注释掉上面几行，直接读取您的 data.csv
    pass

# === Define Styles to avoid overlapping ===
# 定义样式：WarpAsn 用虚线，AoS/SoA 用实线，确保能区分
styles = {
    "AoS":     {"marker": "o", "linestyle": "-",  "color": "tab:blue"},
    "SoA":     {"marker": "s", "linestyle": "-",  "color": "tab:orange"},
    "Shared":  {"marker": "^", "linestyle": "-",  "color": "tab:green"},
    "Reduce":  {"marker": "D", "linestyle": "-",  "color": "tab:red", "linewidth": 2}, # 加粗实线
    "WarpAsn": {"marker": "x", "linestyle": "--", "color": "tab:purple", "linewidth": 2}, # 虚线
    "WarpRed": {"marker": "*", "linestyle": "-.", "color": "tab:brown"}
}

# ------------------------------------------------------------
# Plot 5: All kernels in one big comparison chart (FIXED)
# ------------------------------------------------------------
plt.figure(figsize=(10, 6))
all_methods = ["AoS", "SoA", "Shared", "Reduce", "WarpAsn", "WarpRed"]

grouped = df.groupby("N")

for m in all_methods:
    data = grouped[m].mean()
    # 使用自定义样式
    style = styles.get(m, {"marker": "o"}) 
    plt.plot(data.index, data.values, label=m, **style)

plt.title("All Kernel Methods Comparison (Log Scale N)")
plt.xlabel("N (Dataset Size)")
plt.ylabel("Time (ms)")
plt.xscale("log") # 使用对数坐标轴会让 N=10^4, 10^5, 10^6 分布更均匀，更好看
plt.grid(True, which="both", ls="-", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig("plot_all_kernels_comparison.png")
plt.close()

# ------------------------------------------------------------
# Plot 4: Compare Reduce vs WarpAsn vs WarpRed (FIXED)
# ------------------------------------------------------------
plt.figure(figsize=(8, 5))
methods = ["Reduce", "WarpAsn", "WarpRed"]
for m in methods:
    data = grouped[m].mean()
    style = styles.get(m, {})
    plt.plot(data.index, data.values, label=m, **style)

plt.title("Reduction Strategies: Overlap Analysis")
plt.xlabel("N")
plt.ylabel("Time (ms)")
plt.xscale("log")
plt.grid(True, which="both")
plt.legend()
plt.tight_layout()
plt.savefig("plot_compare_reduce_warpasn_warpred.png")
plt.close()

# ------------------------------------------------------------
# Plot 3: Baseline Comparison (FIXED)
# ------------------------------------------------------------
plt.figure(figsize=(8, 5))
methods = ["AoS", "SoA", "Shared"]
for m in methods:
    data = grouped[m].mean()
    style = styles.get(m, {})
    plt.plot(data.index, data.values, label=m, **style)

plt.title("Baseline Memory Layouts")
plt.xlabel("N")
plt.ylabel("Time (ms)")
plt.xscale("log")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("plot_compare_aos_soa_shared.png")
plt.close()

print("Plots updated with distinct line styles.")