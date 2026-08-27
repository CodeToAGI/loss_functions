# Episode 11 Challenge — Loss Functions

**Train with Three Different Loss Functions and Compare Results**

## Task

1. Take a simple MLP (you can reuse the architecture from EP10 or use the one provided).
2. Train it on a **regression** task using:
   - MSE
   - MAE
   - Huber Loss
3. Train a **binary classifier** using `BCEWithLogitsLoss`.
4. Plot all four loss curves on one figure.
5. Post your plot and comment which one converged fastest.

## How to Run

```bash
pip install torch matplotlib scikit-learn numpy
python ep11_loss_functions.py
