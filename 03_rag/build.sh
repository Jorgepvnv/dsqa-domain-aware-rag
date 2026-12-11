#!/bin/bash
# Builds 03_rag_submission.zip, ready to upload to Codabench.
#
# Same idea as 02_rag/build.sh: the evaluation environment has the libraries
# but not the model weights, and no internet to fetch them, so they travel in
# the zip:
#   docling_models/  Docling's layout model
#   embed_model/     BAAI/bge-base-en-v1.5 (~440 MB) — the embedder
# The reranker is the generator itself (model_id given by the platform), so
# nothing else is needed.
#
# Needs `docling-tools` and `sentence-transformers` (versions pinned in
# requirements-participant.txt) plus `zip`.
set -euo pipefail
cd "$(dirname "$0")"

rm -rf docling_models
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 docling-tools models download layout -o ./docling_models

rm -rf embed_model
# The repo's own files (not SentenceTransformer(...).save()): its modules.json
# uses the classic sentence_transformers.models.* paths that every version
# loads, whereas a save() from a newer local version may not load in the
# evaluation environment's pinned one.
HF_HUB_OFFLINE=0 python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('BAAI/bge-base-en-v1.5', local_dir='embed_model', allow_patterns=[
    'config.json', 'model.safetensors', 'modules.json', 'sentence_bert_config.json',
    'config_sentence_transformers.json', 'special_tokens_map.json', 'tokenizer.json',
    'tokenizer_config.json', 'vocab.txt', '1_Pooling/*'])
"

rm -f ../03_rag_submission.zip
zip -q -r ../03_rag_submission.zip main.py docling_models embed_model -x '__pycache__/*' '*.pyc'
echo "-> ../03_rag_submission.zip"
