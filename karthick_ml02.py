import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from tkinter import *
from tkinter import filedialog
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# Load data
def load_data():
    file_path = filedialog.askopenfilename()
    df = pd.read_csv(file_path)
    return df

# Run K-Means
def run_kmeans():
    df = load_data()
    X = df[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']]
    
    kmeans = KMeans(n_clusters=5)
    df['Cluster'] = kmeans.fit_predict(X)

    # Plotting result
    fig, ax = plt.subplots(figsize=(5, 4))
    scatter = ax.scatter(df['Annual Income (k$)'], df['Spending Score (1-100)'], 
                         c=df['Cluster'], cmap='viridis')
    ax.set_xlabel('Annual Income (k$)')
    ax.set_ylabel('Spending Score (1-100)')
    ax.set_title('Customer Segmentation - KMeans')

    canvas = FigureCanvasTkAgg(fig, master=window)
    canvas.draw()
    canvas.get_tk_widget().pack()

# GUI Setup
window = Tk()
window.title("Customer Segmentation using K-Means")
window.geometry("600x600")

Label(window, text="K-Means Clustering for Customer Segmentation", font=("Arial", 14)).pack(pady=20)
Button(window, text="Select CSV & Run KMeans", command=run_kmeans, bg="green", fg="white").pack(pady=10)

window.mainloop()
