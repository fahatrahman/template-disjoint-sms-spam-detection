# Verified experiment checkpoints

The large checkpoint ZIP files are hosted through the project Kaggle dataset rather than committed to Git:

https://www.kaggle.com/datasets/fahatrahat/cse477-rerun-checkpoints

Verify each downloaded file before using it:

| Checkpoint | SHA-256 |
|---|---|
| `checkpoint_01.zip` | `9b527842dec72e6f85453969a970e9731bbe606e3ff99a567126b07ad1e25449` |
| `checkpoint_02.zip` | `72817f0da51b72c77bdc29f320db635f84cf2c85cd4af025b16c0b119c9c8271` |
| `checkpoint_03.zip` | `83840787d19beb82193026381de1b74126a2b1d15963ae4cb0b7dbc21325a5e6` |
| `checkpoint_03_stability.zip` | `5835a1e70892520bbc051015641bd19432eee5f3a81d5220bdb85b8d8b9a8b29` |
| `checkpoint_04_revised.zip` | `1d4baeb68daa04678569323cef92e168b321e483e6462df9a701a653f652418c` |
| `checkpoint_06_enron.zip` | `207a970d406b64f08b45338b487694c50545c844ee379728671a776c5a1c24b5` |
| `checkpoint_07_banglabert.zip` | `7f6aecedccd9ab37fc3ef8b6ab4bb0b9b6b4e9a1ae756955f7f3bf5bbdcec39b` |
| `checkpoint_08_mbert.zip` | `393e1a4c3d50c5069283f2363831d993f304991587ad1986264fa2272ccd6571` |

The consolidation script needs checkpoints 06, 07, and 08. Extracting is unnecessary; pass the directory containing the ZIP files:

```bash
python scripts/consolidate_paper_results.py --checkpoint-dir /path/to/checkpoints
```
