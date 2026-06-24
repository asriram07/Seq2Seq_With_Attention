# Seq2Seq with Attention — Build Log

A from-scratch build of an LSTM encoder–decoder with Bahdanau attention (inspired by Jay Alammar's [seq2seq + attention visualization post](https://jalammar.github.io/visualizing-neural-machine-translation-mechanics-of-seq2seq-models-with-attention/)), built function-by-function in PyTorch first, with a planned raw-NumPy forward-pass port later.

This log captures what was actually built today: the dataset, the vocab pipeline, dynamic batching/padding, and the start of the embedding layer — including every bug hit, why it happened, and the concept behind the fix.

---

## Project Plan (full roadmap)

1. ✅ Dataset — synthetic multi-category trivia QA
2. ✅ Vocabulary — `word2idx` / `idx2Word`
3. ✅ Question encoding → dynamic batching → padding
4. 🔨 Embedding layer (in progress — mechanics proven, not yet wired into full pipeline)
5. ⏳ Answer encoding (with `<START>`/`<END>` shifting for decoder input/target)
6. ⏳ Single LSTM cell (`nn.LSTMCell`), stepped manually
7. ⏳ Encoder loop (LSTM cell unrolled across all time steps)
8. ⏳ Bahdanau attention scoring
9. ⏳ Decoder step (attention + LSTM + output projection)
10. ⏳ Training loop (full teacher forcing)
11. ⏳ Visualize attention heatmaps
12. ⏳ Port trained weights into raw NumPy forward pass

**Key early decisions locked in:**
- Framework order: PyTorch first (build function-by-function, train it, see attention work) → then port to raw NumPy forward pass as a "prove it by hand" exercise
- RNN cell: LSTM (`nn.LSTMCell`, built-in gate math — not hand-derived yet)
- Attention scoring: **Bahdanau/additive** style (not Luong/dot-product) — chosen specifically to stay faithful to the blog post's framing:
  `score(h_decoder, h_encoder_i) = vᵗ · tanh(W1·h_decoder + W2·h_encoder_i)`
- Tokenization: word-level, shared vocabulary between questions and answers (heavy overlap since it's English→English, not a real translation pair)
- Dataset: synthetic template-based multi-category trivia QA, all answers reworked to be genuinely multi-word (so the decoder loop actually exercises multiple steps, not just one-shot prediction)

---

## 1. Dataset

**Decision:** Real trivia datasets (TriviaQA, Kaggle Q&A) were ruled out — answers are named entities a tiny from-scratch LSTM with no pretrained embeddings has no realistic way to generalize to. Went with **synthetic template-based QA** instead: real Q→A *structure*, but small and fully learnable.

**Categories built:** capitals, colors, animal sounds, animal legs, animal classification, country↔language, country↔continent, opposites, weekdays, fruit colors, famous-person jobs.

**Bugs hit and fixed along the way:**
- *"a octopus" instead of "an octopus"* — a/an grammar wasn't handled by the template filler. Fixed by computing the correct article based on the entity's first letter/sound and injecting it into the template.
- *All answers were 1 word* — fine for proving the architecture works, but meant the decoder would never actually loop more than once, defeating the point of building a seq2seq decoder. Fixed by reworking every category so answers are genuinely 2–4 words (real sentences like *"cairo is the capital"*, not single-word facts padded with filler).
- *Decision to "dirty up" the data* — later, a hand-edited version of the generator dropped category/entity metadata and switched from dict-based examples to plain `(question, answer)` tuples, intentionally, to make the data less structured/cleaner-than-real.

**Final shape:** 293 examples (263 train / 30 val), saved as tab-separated `.txt` files (`question\tanswer\n` per line) rather than JSON, since plain text was simpler for the next pipeline stage.

---

## 2. Vocabulary — `word2idx` / `idx2Word`

### Concept: why raw word indices can't go straight into a model
A word can be mapped to an integer (e.g. `"france" → 91`), but feeding that raw integer into a neural net implies a false numeric relationship — index 91 isn't "close to" index 92 in any meaningful sense, it's just an artifact of insertion order. This is why embeddings exist (see Section 4) — but the *first* step is just getting clean, consistent integer IDs at all.

### Special tokens
Four reserved tokens, fixed at the start of the vocab so their indices never shift:

| Token | Index | Purpose |
|---|---|---|
| `<PAD>` | 0 | Padding filler for batching variable-length sequences |
| `<START>` | 1 | Tells the decoder "begin generating" (first input) |
| `<END>` | 2 | Tells the decoder "stop generating" |
| `<UNK>` | 3 | Fallback for any word not seen during vocab-building |

### Bugs hit and fixed

**Bug — special tokens reserved but never inserted.**
Original code started `counter = 4` (correctly skipping indices 0–3) but never actually added `"<PAD>"`, `"<START>"`, `"<END>"`, `"<UNK>"` as real dict entries. The indices were numerically reserved but the *tokens themselves* didn't exist in `word2idxMap`.
**Fix:** explicitly insert all four as dict entries before the main word-counting loop:
```python
wordMap["<PAD>"] = 0
wordMap["<START>"] = 1
wordMap["<END>"] = 2
wordMap["<UNK>"] = 3
```

**Bug — function returned its own name instead of the dict.**
```python
def word2idx(data):
    wordMap = {}
    ...
    return word2idx   # returns the function object, not the dict!
```
**Fix:** `return wordMap`.

**Bug — dict iteration unpacked wrong.**
```python
for key, value in wordMap:   # crashes — dict keys aren't 2-tuples
```
**Fix:** `for key, value in wordMap.items():`.

**Bug — `.get(word)` with no fallback silently returns `None`.**
A word missing from the vocab returned `None` instead of falling back to `<UNK>`'s index — which would later crash `torch.tensor()` (can't hold `None` as a `long`).
**Fix:** `word2idxMap.get(word, word2idxMap.get("<UNK>"))`.

**Bug — trailing `\n` glued onto answers when reading files.**
```python
files_data.append(line.split("\t"))   # line still has trailing \n
```
Didn't crash (Python's `.split()` with no args treats `\n` as whitespace too, so it got silently absorbed later) — but was sloppy and would break anything that used the raw string directly.
**Fix:** `line = line.strip()` *before* splitting on tab.

### Concept: encoding
Converting a tokenized sentence into a list of vocabulary indices is called **encoding** (distinct from "encoder" in the seq2seq sense — this is just text→numbers). Pipeline shape: *tokenize → build vocab → encode → pad/batch*.

---

## 3. Dynamic Batching & Padding

### Concept: why batching needs padding at all
An LSTM cell itself doesn't require fixed-length input — it just loops once per time step, however many there are. A 5-word question runs the cell 5 times; a 7-word question runs it 7 times. **Padding is not a requirement of the LSTM's math.** It's purely a requirement of **batching**: to process multiple sequences in parallel as a single tensor, every row of that tensor must have the same number of columns, since a tensor is a fixed-shape rectangular grid.

### Concept: static vs dynamic padding
- **Static padding** — pad every sequence in the *entire dataset* to one global max length. Simple, but wastes compute on short sequences padded out to match some unrelated long one elsewhere in the dataset.
- **Dynamic padding** (what was built) — pad only to the longest sequence *within each batch*. More efficient; the pad length is recomputed per batch rather than fixed globally. This is what `collate_fn` does in a real PyTorch `DataLoader` — what was hand-built here is functionally a manual `collate_fn`.

### Bugs hit and fixed, building this up incrementally

**Bug — tried to tensor-ify all 293 variable-length examples at once.**
```python
ValueError: expected sequence of length 5 at dim 1 (got 7)
```
`torch.tensor()` requires a rectangular structure; a list of differently-sized inner lists can't become one tensor. This is the error that triggered the whole padding/batching detour.

**Bug — `batch_data` reset in the wrong order.**
```python
if(i % batchSize == 0):
    i = 0
    batch_data = []
    indices.append(batch_data)   # appends the just-emptied list!
```
Resetting before appending meant the just-collected batch was thrown away and an empty list got saved instead.
**Fix:** append first, *then* reset:
```python
if(i % batchSize == 0):
    indices.append(batch_data)
    i = 0
    batch_data = []
```

**Bug — leftover partial batch dropped.**
293 examples / batch size 8 = 36 full batches + 5 leftover examples that never trigger `i % batchSize == 0`. Without handling this, the last 5 examples were silently lost.
**Fix:** after the main loop, check if anything's left and append it:
```python
if i != 0:
    indices.append(batch_data)
```

**Bug — tried to wrap *all* batches into one single tensor.**
Even after per-batch padding was correct internally, `torch.tensor(indices, ...)` still failed — because different batches pad to *different* lengths (`max_len` is recomputed per batch), and the last batch has only 5 examples instead of 8. A single tensor requires uniform shape across every level, not just within one batch.
**Fix:** return a **list of tensors**, one per batch, instead of one giant tensor:
```python
return [torch.tensor(batch, dtype=torch.long) for batch in indices]
```
This is exactly the shape a real `DataLoader` + `collate_fn` produces: a sequence of independently-shaped `(batch_size, seq_len)` tensors.

**Verification performed:**
- `len(processData())` → `37` batches, matching `293 // 8 + 1` exactly ✅
- First batches: shape `(8, seq_len)` with `seq_len` varying batch to batch (7, 8, 6, etc.) ✅
- Last batch: shape `(5, 6)` — confirms the partial-batch leftover was captured correctly ✅

---

## 4. Embeddings

### Concept: what an embedding actually is
`nn.Embedding` is **a lookup table**, not a computed transformation. It's a matrix of shape `(num_embeddings, embedding_dim)` — `num_embeddings` rows (one per vocab word), each row being `embedding_dim` numbers. Looking up index `91` just returns **row 91**, verbatim — no math happens at lookup time.

The contents of that table start as random noise. They only become meaningful through training: backpropagation nudges the rows for whatever words actually appear in training data, gradually moving them toward values that help the model do well on the task. Words never seen during training keep their random initial vector forever (see "cold embeddings" below).

### Bug/misconception — confusing `num_embeddings` with the output's dimensionality
Given `nn.Embedding(270, 16)`, the natural-seeming guess is that the output should reflect `270` somewhere (vocab size) rather than `16`. This is backwards:
- `270` (`num_embeddings`) = how many rows the table *has* — i.e. how many distinct indices it's prepared to look up. It describes the table's **capacity**, not the output shape.
- `16` (`embedding_dim`) = how many numbers represent **one** word. This *is* what shows up in the output shape.

An input of shape `(8, 8)` (8 sequences × 8 word-indices each) becomes `(8, 8, 16)` after embedding — each single integer is replaced by its 16-number row. `270` never appears in the output because it was never the *content*, only the *range of valid lookups*. (Analogy used: a phone book with 270 entries, each entry's value a 16-digit code — looking up one name returns one 16-digit code, not all 270 entries.)

### Bug — `torch.nn()` is not a valid construction
```python
model = torch.nn()   # nn is a module/namespace, not a callable class
```
**Fix:** construct the actual layer class: `nn.Embedding(vocab_size, embedding_dim)`, with `import torch.nn as nn` (separate from plain `import torch`).

### Verification performed
Passed a real batch tensor `(8, 8)` through `nn.Embedding(270, 16)` → got `(8, 8, 16)` back, confirming `nn.Embedding` is automatically batch-aware (no manual looping needed across the batch or sequence dimensions — it embeds every index in the input tensor in one call).

---

## 5. Concepts Learned (terminology reference — useful for interviews too)

| Term | What it means | Why it matters here |
|---|---|---|
| **Encoder / Decoder (seq2seq)** | Encoder RNN reads input, keeping all hidden states (not just the last); decoder RNN generates output token-by-token, attending back over encoder states at each step | Core architecture being built |
| **Bahdanau / additive attention** | `score = vᵗ·tanh(W1·h_dec + W2·h_enc)` — a small learned feedforward layer scores decoder state against each encoder state | Chosen scoring function, matches the source blog post |
| **Luong / dot-product attention** | `score = h_dec · h_enc` — simpler, no extra learned weights | The alternative *not* chosen, for contrast |
| **Encoding** | Converting tokens → vocabulary integer IDs | First step of the data pipeline |
| **OOV (out-of-vocabulary)** | A word not present in the vocab at all | Handled via `<UNK>` |
| **Cold / undertrained embeddings** | A vocab word's embedding row that's rarely or never seen during training, so it never gets meaningfully updated | Why `<UNK>` exists; why coverage matters |
| **Pretrained embeddings** | Initializing embedding rows from vectors trained on a large external corpus (GloVe, word2vec, BERT) instead of random noise | Standard fix for small-dataset / rare-word problems — common interview follow-up |
| **Subword tokenization (BPE, WordPiece)** | Splitting words into smaller reusable chunks so rare whole words still get partial signal from their pieces | The modern alternative to word-level tokenization; what GPT/BERT actually use |
| **Static padding** | Pad every sequence to one global max length | Simple but compute-wasteful |
| **Dynamic padding** | Pad only to the longest sequence within each batch | What was built; matches `collate_fn` behavior |
| **Masking** | A 1/0 tensor marking real vs. padded positions, used to neutralize padding's effect *after* computation (force attention scores to `-∞` at pad positions, zero out loss at pad positions) | Padding alone corrupts results without this — not yet implemented, flagged for the attention step |
| **Packed sequences** (`pack_padded_sequence`) | A PyTorch technique that tells the RNN each sequence's real length so it skips computation on padding entirely, rather than running-then-masking | More efficient alternative to masking; not yet used |
| **`collate_fn`** | The function a real PyTorch `DataLoader` calls per-batch to assemble + pad that batch | What was manually hand-built today, conceptually |
| **Teacher forcing** | During training, feed the decoder the *ground-truth* previous token at each step, regardless of what it actually predicted | Decided strategy for the training loop — stabilizes early training |
| **Exposure bias** | The train/inference mismatch created by teacher forcing — at inference there's no ground truth to feed, so the model must condition on its own (possibly wrong) predictions, which it never practiced during training | Known limitation, accepted for this project's scope |
| **Scheduled sampling** | A fix for exposure bias: probabilistically mix ground-truth and model-predicted tokens during training, shifting from mostly-ground-truth early to mostly-model-predicted later | Considered, deliberately **not** used for v1 — full teacher forcing chosen instead for simplicity |
| **Hyperparameter** | A setting chosen by the builder (e.g. `embedding_dim`), not learned by the model | `embedding_dim=16` is the first hyperparameter choice made in this build |
| **`dtype` mismatches** | Embedding/index operations require `torch.long`; matrix-multiply operations expect `torch.float32` — mixing these throws runtime errors | Hit conceptually when discussing why `torch.tensor(..., dtype=torch.long)` is required, not optional |

---

## 6. Open Items (carried into next session)

- **Answer-side encoding** — not yet built. Needs the same encode→batch→pad treatment as questions, *plus* the extra `<START>`/`<END>` shift:
  - **Decoder input** = `<START>` + answer words (shifted right)
  - **Decoder target** = answer words + `<END>` (shifted left)
  - Both same length, offset by one position — this is what lets teacher forcing work at every time step.
- **Masking** — discussed conceptually (attention scores → `-∞` at pad positions; loss zeroed at pad positions) but not implemented yet. Needed once attention and the training loop are built.
- **Shuffling before batching** — current batches are formed by simple sequential slicing of the dataset (first 8, next 8, ...), not shuffled. Flagged as worth doing before real training, not yet done.
- **Single `nn.LSTMCell` step** — decided to use the built-in cell (gate math hidden) rather than hand-deriving gates, since hand-derived gate math is planned for the later raw-NumPy port instead.
- **Encoder loop, Bahdanau attention, decoder step, training loop, attention heatmap visualization** — all still ahead, per the roadmap above.

---

## 7. Files Produced So Far

- `generate_dataset.py` — synthetic QA dataset generator (templates, categories, article a/an logic)
- `qa_train.txt` / `qa_val.txt` — tab-separated `(question, answer)` pairs
- `dataLoader.py` (or equivalent) — `loadData`, `word2idx`, `idx2Word`
- `training.py` (or equivalent, working file) — `processData()`: encode → dynamic batch → pad → list of per-batch tensors; embedding layer construction and first shape tests