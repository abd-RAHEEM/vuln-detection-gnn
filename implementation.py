import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
import ast  # For Python code to AST parsing (multi-language requires additional parsers)

class VulGNNModel(nn.Module):
    def __init__(self, bert_path='microsoft/codebert-base', gnn_hidden=256):
        super().__init__()
        self.codebert = AutoModel.from_pretrained(bert_path)
        self.gnn1 = GCNConv(self.codebert.config.hidden_size, gnn_hidden)
        self.gnn2 = GCNConv(gnn_hidden, gnn_hidden)
        self.classifier = nn.Linear(gnn_hidden, 2)
    
    def forward(self, input_ids, attention_mask, edge_index):
        bert_repr = self.codebert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        # Flatten bert_repr to match graph node shape
        node_features = bert_repr.mean(dim=1)
        x = self.gnn1(node_features, edge_index)
        x = torch.relu(x)
        x = self.gnn2(x, edge_index)
        out = self.classifier(x)
        return out

# Example: Preprocess code to AST, encode to graph, generate edge_index and node_features
def code_to_graph(code_str):
    tree = ast.parse(code_str)
     # Implement AST traversal to generate node_features and edge_index
    # Node features via CodeBERT embeddings, edge_index as AST connections
    return Data(x, edge_index)  # x: node feature matrix, edge_index: graph edge tensor

# For explainability
import shap

def explain_prediction(model, inputs):
    explainer = shap.DeepExplainer(model, inputs)
    shap_values = explainer.shap_values(inputs)
    # Returns per-token/statement attributions
    return shap_values

import ast
import astpretty  # For pretty-printing AST (install via pip install astpretty)

# Sample Python code snippet
code_snippet = """
def add(a, b):
    return a + b

x = add(3, 4)
"""

# Parse the code to AST
tree = ast.parse(code_snippet)

# Pretty print the AST tree structure
astpretty.pprint(tree)
from transformers import AutoTokenizer

# Initialize CodeBERT tokenizer
tokenizer = AutoTokenizer.from_pretrained("microsoft/codebert-base")

# Tokenize the same code snippet
tokens = tokenizer.tokenize(code_snippet)
token_ids = tokenizer.convert_tokens_to_ids(tokens)

# Display tokenized output and token ids
print("Tokens:", tokens)
print("Token IDs:", token_ids)

# Also print attention mask example
encoding = tokenizer(code_snippet, return_tensors='pt')
print("Input IDs:", encoding['input_ids'])
print("Attention Mask:", encoding['attention_mask'])
import torch
import torch.nn as nn
from transformers import AutoModel

from torch_geometric.nn import GCNConv
from torch_geometric.data import Data

# Define minimal GNN model using CodeBERT embeddings (from conceptual snippet)
class VulGNNModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.codebert = AutoModel.from_pretrained("microsoft/codebert-base")
        self.gnn1 = GCNConv(768, 256)
        self.gnn2 = GCNConv(256, 256)
        self.classifier = nn.Linear(256, 2)

    def forward(self, input_ids, attention_mask, edge_index):
        # Get CodeBERT token embeddings (shape: [batch_size, seq_len, hidden])
        bert_output = self.codebert(input_ids=input_ids, attention_mask=attention_mask)
        token_embeds = bert_output.last_hidden_state  # [batch_size, seq_len, 768]

        # For simplicity, mean pool token embeddings per sample to get node features (shape: [batch_size, 768])
        node_features = token_embeds.mean(dim=1)

        # Apply first GNN conv layer
        x = self.gnn1(node_features, edge_index)
        x = torch.relu(x)

        # Second GNN conv layer
        x = self.gnn2(x, edge_index)
        x = torch.relu(x)

        # Classifier on each node embedding (binary classification)
        out = self.classifier(x)
        return out

# Instantiate the model
model = VulGNNModel()

# Create dummy input tensors
batch_size = 4
seq_len = 50  # token length
input_ids = torch.randint(0, 1000, (batch_size, seq_len))  # Random token IDs
attention_mask = torch.ones(batch_size, seq_len).long()  # Assume no padding

# Create a dummy edge_index for GNN with batch_size nodes (fully connected-like for simplicity)
edge_index = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3], [1, 0, 3, 2, 2, 3, 0, 1]], dtype=torch.long)

# Run forward pass
outputs = model(input_ids, attention_mask, edge_index)

print("Model output shape:", outputs.shape)
print("Model outputs:", outputs)
import torch
import torch.nn as nn
import shap
import numpy as np
import matplotlib.pyplot as plt

# Define a simple dummy model for illustration
class DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10, 5)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(5, 2)  # binary output

    def forward(self, x):
        x = self.relu(self.fc1(x))
        return self.fc2(x)

# Instantiate dummy model and dummy input data
dummy_model = DummyModel()
dummy_model.eval()

# Create dummy input data (10 features per sample, 100 samples)
X = np.random.rand(100, 10).astype(np.float32)

# Wrap model for SHAP with a prediction function
def model_predict(data):
    data_tensor = torch.from_numpy(data)
    with torch.no_grad():
        output = dummy_model(data_tensor)
    return output.numpy()

# Create SHAP explainer using KernelExplainer (model-agnostic)
explainer = shap.KernelExplainer(model_predict, shap.kmeans(X, 10))

# Compute SHAP values for first 10 samples
shap_values = explainer.shap_values(X[:10])

# Plot SHAP summary plot for class 0
shap.summary_plot(shap_values[0], X[:10], feature_names=[f"f{i}" for i in range(10)])
plt.savefig("shap_summary_plot.png")  # Save figure as image (optional)
plt.show()
