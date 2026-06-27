"""
Save CLIP embeddings from run2_visual_meta.csv into:
    clip_embeddings.npy     — shape (N, 512) float32 array
    clip_embedding_index.csv — video_id -> row index mapping

Usage later:
    embeddings, index_df = load_embeddings()
    row = index_df[index_df["video_id"] == "7633101..."]["row_index"].values[0]
    vector = embeddings[row]
"""

import pandas as pd
import numpy as np
import ast
import os

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

RUN2_META_FILE   = "tiktok_data/run2/run2_visual_meta.csv"
OUTPUT_DIR       = "tiktok_data/master"
NPY_FILE         = os.path.join(OUTPUT_DIR, "clip_embeddings.npy")
INDEX_FILE       = os.path.join(OUTPUT_DIR, "clip_embedding_index.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def clean_video_id(raw_id):
    try:
        return str(int(float(raw_id)))
    except Exception:
        return str(raw_id)


def parse_embedding(val):
    """Parse embedding stored as string list in CSV."""
    try:
        if isinstance(val, str):
            return ast.literal_eval(val)
        return None
    except Exception:
        return None


# ─────────────────────────────────────────────
# LOAD RUN 2
# ─────────────────────────────────────────────

print("Loading run2_visual_meta.csv...")
df = pd.read_csv(RUN2_META_FILE, dtype={"video_id": str})
df["video_id"] = df["video_id"].apply(clean_video_id)

# Keep only rows with embeddings
df = df[df["clip_embedding"].notna()].reset_index(drop=True)
print(f"Rows with embeddings : {len(df):,}")

# ─────────────────────────────────────────────
# PARSE EMBEDDINGS
# ─────────────────────────────────────────────

print("Parsing embeddings...")
df["embedding_parsed"] = df["clip_embedding"].apply(parse_embedding)

# Drop any that failed to parse
df = df[df["embedding_parsed"].notna()].reset_index(drop=True)
print(f"Successfully parsed  : {len(df):,}")

# ─────────────────────────────────────────────
# SAVE .npy
# ─────────────────────────────────────────────

embeddings = np.array(df["embedding_parsed"].tolist(), dtype=np.float32)
print(f"Embedding matrix shape: {embeddings.shape}")  # (N, 512)

np.save(NPY_FILE, embeddings)
print(f"Saved embeddings -> {NPY_FILE}")

# ─────────────────────────────────────────────
# SAVE INDEX
# ─────────────────────────────────────────────

index_df = pd.DataFrame({
    "video_id":  df["video_id"].values,
    "row_index": df.index.values,
})
index_df.to_csv(INDEX_FILE, index=False)
print(f"Saved index      -> {INDEX_FILE}")

# ─────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────

npy_size_mb = os.path.getsize(NPY_FILE) / (1024 * 1024)
idx_size_mb = os.path.getsize(INDEX_FILE) / (1024 * 1024)

print("\n" + "=" * 50)
print("CLIP EMBEDDING SAVE SUMMARY")
print("=" * 50)
print(f"Total embeddings saved : {len(df):,}")
print(f"Embedding dimensions   : {embeddings.shape[1]}")
print(f"clip_embeddings.npy    : {npy_size_mb:.1f} MB")
print(f"clip_embedding_index   : {idx_size_mb:.2f} MB")
print("=" * 50)
print("\nTo load later:")
print("  import numpy as np")
print("  import pandas as pd")
print("  embeddings = np.load('tiktok_data/master/clip_embeddings.npy')")
print("  index_df   = pd.read_csv('tiktok_data/master/clip_embedding_index.csv')")
print("\nTo get embedding for a specific video_id:")
print("  row = index_df[index_df['video_id'] == '<video_id>']['row_index'].values[0]")
print("  vector = embeddings[row]  # shape (512,)")