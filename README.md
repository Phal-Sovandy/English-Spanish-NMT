# English → Spanish Neural Machine Translation

Three sequence-to-sequence models for English → Spanish translation, built in PyTorch and compared on the Tatoeba dataset: a GRU encoder-decoder, a GRU with dot-product attention, and a Transformer.

> **Note:** This is a practice project for learning these architectures and methods. Each model was trained for only about 15 epochs, so the results aren't strong yet.

## Method

- **Data:** [`ageron/tatoeba_mt_train`](https://huggingface.co/datasets/ageron/tatoeba_mt_train) (`eng-spa`). The `validation` split is divided into train and validation sets, and the `test` split is used for testing.
- **Tokenizer:** a BPE tokenizer with a 10k vocabulary, shared by English and Spanish, trained on the training set. Each sentence is wrapped as `<s> … </s>`.
- **Models:**
  - **GRU:** 2-layer GRU encoder-decoder. The encoder's final hidden state initializes the decoder.
  - **Multiplicative Attention:** the same GRU model with scaled dot-product (Luong-style) attention over the encoder outputs.
  - **Transformer:** `nn.Transformer` with 2 encoder and 2 decoder layers, 128-dim embeddings, 4 heads and learned positional embeddings.
- **Training:** teacher forcing, cross-entropy loss that ignores padding, Adam, a cosine learning-rate schedule with warm restarts, and gradient clipping. Up to 15 epochs, with early stopping on validation BLEU.
- **Evaluation:** SacreBLEU (`torchmetrics`) on translations generated with greedy decoding and with beam search (k=5).

## Results

| Model | Best Val BLEU | Test BLEU (greedy) |
|---|---|---|
| GRU | 17.13 | 12.61 |
| Multiplicative Attention | **25.56** | **20.10** |
| Transformer | 23.70 | 19.63 |

Attention is the biggest improvement. Both GRU-based models overfit heavily (train BLEU above 90). The small Transformer overfits much less and was still improving at epoch 15.

## Example

| English | GRU | Attention | Transformer |
|---|---|---|---|
| I am a college student. | Soy universitario. | Soy universitario. | Soy estudiante universitario. |
| Good morning, how are you? | ¡Buenas noches, ¿cómo te? | ¡Buen día, ¿cómo están? | Buenas noches, ¿cómo estás? |
| I don't know what to do. | No sé qué hacer. | No sé qué hacer. | No sé qué hacer. |

```python
# after running the notebook setup cells
attn_model.load_state_dict(torch.load("models/best_nmt_attention_model.pt", map_location=DEVICE))
translate(attn_model, ["I don't know what to do."])               # greedy
beam_search_translate(attn_model, "I don't know what to do.", beam_width=5)
```

## Structure

```
notebook.ipynb   # data, tokenizer, models, training and evaluation
models/          # trained checkpoints (best validation BLEU)
```
