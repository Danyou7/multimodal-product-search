---
title: Multimodal Product Search
emoji: 👕
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.50.0
python_version: "3.11"
app_file: app.py
pinned: false
short_description: Search fashion products by text (EN/ID) or by photo with CLIP
---

# Multimodal Product Search (CLIP)

Search 10,012 fashion products by text or by photo. Images and text are embedded with CLIP ViT-B/32
(`open_clip`, OpenAI weights) into one vector space and searched with FAISS (cosine similarity). Indonesian queries are
translated to English with `Helsinki-NLP/opus-mt-id-en` first, the best method for Indonesian in the evaluation.

Code, evaluation and results: https://github.com/Danyou7/multimodal-product-search

Data: [Fashion Product Images (Small)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small)
by Param Aggarwal, MIT licence.
