
# Vulnerability Detection with GNN and CodeBERT
## Overview
This project aims to enhance automated vulnerability detection in source code by integrating Graph Neural Networks (GNN) and CodeBERT embeddings. The goal is to accurately identify security flaws at both fine-grained (statement-level) and holistic (function-level) scales, while providing explainability of model decisions.

---

## Features
- Parses source code into Abstract Syntax Trees (ASTs)
- Extracts graph data representing code structure
- Uses CodeBERT for contextual code embedding
- Applies Graph Neural Networks for relationship-rich learning
- Implements explainability via SHAP values
- Evaluates on benchmark vulnerability datasets

---

## Installation
### Requirements
- Python 3.8+
- PyTorch
- PyTorch Geometric
- Transformers
- SHAP
- Matplotlib
- Additional dependencies listed in `requirements.txt`


