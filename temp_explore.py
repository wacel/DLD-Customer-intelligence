import pandas as pd
import io
 #THIS FOR DATA INFO
def explore_data():
    print("Loading sample...")
    df = pd.read_csv('Transactions.csv', nrows=1000)
    
    with open('data_info.txt', 'w', encoding='utf-8') as f:
        f.write("--- HEAD (5 rows) ---\n")
        f.write(df.head(5).to_markdown())
        f.write("\n\n--- INFO ---\n")
        buf = io.StringIO()
        df.info(buf=buf, verbose=True, show_counts=True)
        f.write(buf.getvalue())
        
        f.write("\n\n--- MISSING VALUES (Sample 1000) ---\n")
        f.write(df.isnull().sum().to_string())
        
        f.write("\n\n--- UNIQUE VALUES (Sample 1000) ---\n")
        f.write(df.nunique().to_string())

    print("Exploration data saved to data_info.txt")

if __name__ == "__main__":
    explore_data()