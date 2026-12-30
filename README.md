# Pocket LM Lab

A CPU experiment in measuring what a smaller language model actually costs. Train a next-byte MLP from scratch with NumPy. Adapt its output head, prune weights, quantize them, and compare all variants on exactly the same held-out suffix.

```sh
python -m pip install -r requirements.txt
python lab.py --seed 27 --save small.npz
python -m unittest -v
```

Use Python 3.10+ and a fresh output path. Supply your own local file with `--corpus notes.txt`. The bundled original station log is a toy corpus. Its test scores do not predict model quality on other text.

| Stage | What changes |
|---|---|
| Pretraining | Optimize a 6-byte context embedding, tanh hidden layer and 256-way head by minibatch SGD |
| Adaptation | Freeze embeddings and hidden weights, fit only the head to the next split |
| Pruning | Drop the lowest 40% of magnitudes in each matrix |
| Quantization | Store signed int8 matrices plus float32 scales per column |

The data is split by byte in file order (65%, 20%, 15%) before making windows. No context crosses splits. Bits per byte is average held-out cross entropy in base 2, lower is better. Bytes count tensor payloads including scales, excluding archive headers. Zeros count dequantized weights. Dense pruning alone saves no storage.

The saved archive contains the pruned int8 variant. Restore it with `lab.unpack(numpy.load("small.npz", allow_pickle=False))`. Evaluation uses float32 after dequantization, so these numbers describe storage and error, without claiming faster inference.

Example run on the included text, seed 27, Python 3.12 and NumPy 2.6. The tuned model used 37,376 bytes at 3.139 bits per byte. The pruned int8 variant used 10,496 bytes at 3.151 bits per byte. Results may vary with the math library.

中文说明：在 CPU 上完成小模型预训练、冻结层微调、剪枝和量化。用同一份留出数据衡量存储节约和预测误差，附梯度数值检验。
