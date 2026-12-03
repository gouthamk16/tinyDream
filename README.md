# tinyDream

Lightweight *EEG-to-image reconstruction* from consumer-grade brainwaves.

![Average Event-Related Potential (ERP) across all 20 subjects (Alljoined-1.6M)](assets/alljoined_erp.png)

*Average Event-Related Potential (ERP) and scalp topographies across all 20 subjects (1.6M trials), from [Xu et al. (2025)](https://arxiv.org/abs/2508.18571)*

## Goal

Reconstruct visual stimuli directly from noisy, affordable 32-channel EEG signals.

## Dataset

We use [Alljoined-1.6M](https://huggingface.co/datasets/Alljoined/Alljoined-1.6M) ([paper](https://arxiv.org/abs/2508.18571)), a large-scale RSVP visual EEG dataset recorded on a consumer 32-channel wet-electrode headset (EMOTIV FLEX2):

- **Scale:** 1.6M+ trials across 20 subjects (16,740 THINGS natural images).
- **Signal:** Preprocessed, baseline-corrected, MVNN-whitened epochs of shape `(32, 250)` (250 Hz, 0–1000 ms post-stimulus).
- **Zero-shot split:** 1,654 training object categories (~4 repeats/image) and 200 disjoint test categories (~80 repeats/image).

## Exploration

See [`data_analysis.ipynb`](data_analysis.ipynb) for detailed dataset analysis.
