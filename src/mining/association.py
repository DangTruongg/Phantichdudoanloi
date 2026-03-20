import pandas as pd
import numpy as np
from mlxtend.frequent_patterns import apriori, association_rules
from ..data.loader import get_data_schema


def create_transaction_database(df, config):
    schema = get_data_schema()
    bin_cols = ['AirTemp_bin', 'ProcTemp_bin', 'RotSpeed_bin', 'Torque_bin']
    
    transactions = []
    for _, row in df.iterrows():
        items = []
        for col in bin_cols:
            if col in df.columns and pd.notna(row[col]):
                items.append(f"{col}_{int(row[col])}")
        
        for flag in schema['failure_flags']:
            if row[flag] == 1:
                items.append(flag)
        
        if row[schema['target_classification']] == 1:
            items.append('FAILURE')
        
        transactions.append(items)
    
    return transactions


def create_itemset_matrix(transactions):
    all_items = set()
    for trans in transactions:
        all_items.update(trans)
    
    item_list = sorted(list(all_items))
    matrix = []
    
    for trans in transactions:
        row = [1 if item in trans else 0 for item in item_list]
        matrix.append(row)
    
    df_matrix = pd.DataFrame(matrix, columns=item_list)
    return df_matrix, item_list


def mine_frequent_itemsets(df_matrix, config):
    min_support = config['mining']['apriori_min_support']
    frequent_itemsets = apriori(df_matrix, min_support=min_support, use_colnames=True)
    return frequent_itemsets


def extract_rules(frequent_itemsets, config):
    if len(frequent_itemsets) == 0:
        return pd.DataFrame()
    
    min_confidence = config['mining']['apriori_min_confidence']
    rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=min_confidence)
    
    if len(rules) > 0:
        rules['antecedent_str'] = rules['antecedents'].apply(lambda x: ', '.join(list(x)))
        rules['consequent_str'] = rules['consequents'].apply(lambda x: ', '.join(list(x)))
        rules = rules.sort_values('confidence', ascending=False)
    
    return rules


def get_failure_related_rules(rules):
    if len(rules) == 0:
        return rules
    
    failure_rules = rules[
        rules['consequent_str'].str.contains('FAILURE|TWF|HDF|PWF|OSF|RNF', na=False, regex=True)
    ]
    return failure_rules.head(20)
