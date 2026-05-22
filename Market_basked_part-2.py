import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from mlxtend.frequent_patterns import apriori
from mlxtend.frequent_patterns import association_rules

# ---------------------------------------------------------
# PHASE 1: DATA LOADING
# ---------------------------------------------------------
# Replace with your actual file path or just use the file name if in the same folder
file_path = r"part_2_market_basket_analysis cleaned data.csv"

try:
    df = pd.read_csv(file_path, encoding='unicode_escape')
    print("Dataset loaded successfully!")
except FileNotFoundError:
    print(f"Error: Could not find {file_path}.")

print("\n--- DATA OVERVIEW ---")
print(df.head())

# ---------------------------------------------------------
# PHASE 2: BASKET CREATION (DATA TRANSFORMATION)
# ---------------------------------------------------------
# To run Apriori, we must pivot the data. 
# Rows = Transactions, Columns = Products, Values = Quantity
print("\nCreating Market Basket matrix...")

basket = (df.groupby(['TransactionID', 'ProductName'])['Quantity']
          .sum().unstack().reset_index().fillna(0)
          .set_index('TransactionID'))

# The Apriori algorithm needs exactly 1 (Item Present) or 0 (Item Not Present)
# We map any quantity > 0 to 1, and 0 stays 0.
def encode_units(x):
    if x <= 0:
        return 0
    if x >= 1:
        return 1

basket_encoded = basket.map(encode_units)

print(f"Basket created with {basket_encoded.shape[0]} transactions and {basket_encoded.shape[1]} unique products.")

# ---------------------------------------------------------
# PHASE 3: APRIORI ALGORITHM & RULE GENERATION
# ---------------------------------------------------------
print("\nRunning Apriori Algorithm...")

# 1. Find Frequent Itemsets
# min_support=0.01 means the item combo must appear in at least 1% of all transactions.
# (If no rules generate, lower this to 0.005. If too many generate, raise it to 0.05)
frequent_itemsets = apriori(basket_encoded, min_support=0.01, use_colnames=True)

# 2. Generate Association Rules
# We filter for rules that have a minimum Lift of 1.0 (meaning they are positively correlated)
rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1.0)

# Sort the rules from highest Lift to lowest to find the absolute best business insights
rules = rules.sort_values('lift', ascending=False).reset_index(drop=True)

# Clean up the output formatting for readability
rules['antecedents'] = rules['antecedents'].apply(lambda x: ', '.join(list(x)))
rules['consequents'] = rules['consequents'].apply(lambda x: ', '.join(list(x)))

print("\n--- TOP 10 ASSOCIATION RULES ---")
display_cols = ['antecedents', 'consequents', 'support', 'confidence', 'lift']
print(rules[display_cols].head(10).round(3))

# ---------------------------------------------------------
# PHASE 4: BUSINESS INSIGHTS SUMMARY
# ---------------------------------------------------------
# Let's extract the #1 strongest rule dynamically for your README
if not rules.empty:
    top_rule = rules.iloc[0]
    print("\n--- KEY BUSINESS INSIGHT ---")
    print(f"When customers buy '{top_rule['antecedents']}', there is a {top_rule['confidence']*100:.1f}% chance they will also buy '{top_rule['consequents']}'.")
    print(f"This pairing has a Lift of {top_rule['lift']:.2f}, meaning they are highly correlated.")
    
    print("\n* RECOMMENDED ACTION:")
    print(f"Create a bundle deal combining {top_rule['antecedents']} and {top_rule['consequents']}.")
    print("If an e-commerce site, trigger an 'Often Bought Together' pop-up. If physical retail, place these items in adjacent aisles.")

# ---------------------------------------------------------
# PHASE 5: DATA VISUALIZATION
# ---------------------------------------------------------
sns.set_theme(style="whitegrid")

if not rules.empty:
    # 1. SCATTER PLOT: Support vs Confidence
    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        x="support", 
        y="confidence", 
        size="lift", 
        hue="lift", 
        palette="viridis", 
        sizes=(20, 200), 
        data=rules
    )
    plt.title("Market Basket Analysis: Support vs. Confidence", fontsize=14, fontweight='bold')
    plt.xlabel("Support (How frequently the rule occurs)", fontsize=12)
    plt.ylabel("Confidence (Likelihood of buying Consequent)", fontsize=12)
    plt.legend(title="Lift", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.show()
    print("-> Note for Notebook: This scatter plot visualizes the strength of our product rules. The best rules are located in the top right (High Support, High Confidence) and are colored brightly to represent High Lift.\n")

    # 2. BAR CHART: Top 10 Rules by Lift
    # Create a clean label combining Antecedent -> Consequent
    top_10 = rules.head(10).copy()
    top_10['Rule'] = top_10['antecedents'] + " -> " + top_10['consequents']
    
    plt.figure(figsize=(12, 6))
    sns.barplot(x="lift", y="Rule", data=top_10, palette="magma")
    plt.title("Top 10 Product Combinations by Lift", fontsize=14, fontweight='bold')
    plt.xlabel("Lift Score (Higher = Stronger Connection)", fontsize=12)
    plt.ylabel("Product Rule", fontsize=12)
    plt.tight_layout()
    plt.show()
    print("-> Note for Notebook: This bar chart highlights the 10 most powerful product pairings. These specific combinations should be prioritized for cross-selling and promotional bundling.")
else:
    print("\nNo rules were generated. Try lowering the 'min_support' parameter in the apriori function.")