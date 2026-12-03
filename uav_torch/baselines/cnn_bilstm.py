"""Legacy import only. cnn now means CNN+unidirectional LSTM with micro-Doppler."""
from .cnn_lstm import CNNLSTMMicroDoppler
# Old checkpoints are incompatible; this alias preserves source imports, not weights.
CNNBiLSTMAttention = CNNLSTMMicroDoppler
