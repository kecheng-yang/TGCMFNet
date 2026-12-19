# TGCMFNet: A Text-Guided Cross-Modal Fusion Network for Multimodal Remote Sensing Image Classification

Official PyTorch implementation of **TGCMFNet**:
**"TGCMFNet: A Text-Guided Cross-Modal Fusion Network for Multimodal Remote Sensing Image Classification"**
by Baokai Zu, Kecheng Yang, Hairong Yan, Yafang Li, Hongyuan Wang, and Ziping He.

---

## Description

Hyperspectral image (HSI) classification in remote sensing is often challenged by spectral redundancy, limited geometric context, cross-modal heterogeneity, and scarce ground-truth annotations. **TGCMFNet** addresses these challenges by jointly integrating hyperspectral imagery, LiDAR/SAR structural data, and CLIP-encoded textual semantic priors in a unified three-stage deep fusion framework:

- **Cross-Modal Interaction Transformer Module (CMIM):** Cascades Cross-Modal Attention and intra-modal Self-Attention to enable early inter-modality information exchange and long-range intra-modality feature refinement.
- **Modality Bridging and Alignment Module (MBAM):** Combines an Attention-based Feature Fusion Module (AFFM) with structure-aware contrastive learning across self-fused and cross-fused global tokens to reduce domain discrepancies and build a modality-invariant latent space.
- **Vision-Text Alignment Module (VTAM):** Leverages a pre-trained CLIP text encoder and bidirectional vision-language contrastive learning with class-level textual prompts (canonical class prompts plus LLM-generated spectral and geometric descriptions) to inject high-level semantic supervision and improve generalization under limited labeled samples.

---

## Dataset Information

Experiments in the paper are conducted on four publicly available third-party multimodal remote sensing benchmarks. Due to third-party licensing and file-size constraints, raw `.mat` dataset files are not redistributed in this repository and must be obtained from their respective original sources:

| Dataset | Modalities | Spatial Size | HSI Bands | Aux. Bands | Classes | Official / Public Source |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Houston2013** | HSI (CASI-1500) + LiDAR | 349 × 1905 | 144 | 1 | 15 | University of Houston (2013 IEEE GRSS Data Fusion Contest): https://machinelearning.ee.uh.edu/2013-ieee-grss-data-fusion-contest/ <br> IEEE GRSS Portal: https://www.grss-ieee.org/community/technical-committees/2013-ieee-grss-data-fusion-contest/ |
| **MUUFL Gulfport** | HSI (CASI-1500) + LiDAR | 325 × 220 | 64 | 1–2 | 11 | GatorSense (University of Florida): https://github.com/GatorSense/MUUFLGulfport |
| **Trento** | HSI (AISA Eagle) + LiDAR | 166 × 600 | 63 | 1 | 6 | Public benchmark repository: https://github.com/tyust-dayu/Trento |
| **Augsburg** | HSI (HySpex) + Sentinel-1 SAR | 332 × 485 | 180 | 4 | 7 | ISPRS S2FL project: https://github.com/danfenghong/ISPRS_S2FL <br> Original paper DOI: https://doi.org/10.1016/j.isprsjprs.2021.05.011 |

### Expected Dataset Directory Layout

After downloading and converting/preparing the MATLAB `.mat` files, place them under `datasets/<dataset_name>/` with the exact filenames and internal `.mat` variable keys expected by `utils.py`:

```text
TGCMFNet-main/
└── datasets/
    ├── houston2013/
    │   ├── HSI_data.mat      # MATLAB key: 'HSI_data'   (H x W x Bands)
    │   ├── LiDAR_data.mat    # MATLAB key: 'LiDAR_data' (H x W or H x W x C)
    │   └── All_Label.mat     # MATLAB key: 'All_Label'  (H x W, 0 = unlabeled, 1..C = classes)
    ├── muufl/
    │   ├── HSI_data.mat
    │   ├── LiDAR_data.mat
    │   └── All_Label.mat
    ├── trento/
    │   ├── HSI_data.mat
    │   ├── LiDAR_data.mat
    │   └── All_Label.mat
    └── augsburg/
        ├── HSI_data.mat
        ├── LiDAR_data.mat
        └── All_Label.mat
```

*Note:* The `datasets/houston2013/` and `datasets/muufl/` folders currently include preview PNG visualizations (`HSI_data.png`, `LiDAR_data.png`) for illustration only.

---

## Code Information

### Repository Structure

```text
TGCMFNet-main/
├── demo.py                     # Main CLI entry point for training and evaluation
├── TGCMFNet.py                 # Core TGCMFNet architecture (CNN, ViT, CLIP text branch, VTAM) & training/test loops
├── CMIM_MBAM.py                # CMIM (Cross-Modal & Self-Attention), AFFM, and MBAM contrastive alignment
├── utils.py                    # Dataset loading, class text prompts, normalization, patch extraction, & metrics
├── clip.py                     # CLIP tokenizer wrapper and model loading utilities
├── simple_tokenizer.py         # Byte-Pair Encoding (BPE) text tokenizer for CLIP
├── requirements.txt            # Python package dependencies
├── LICENSE                     # MIT open-source license
├── README.md                   # Project documentation and reproduction instructions
├── ViT-B-32.pt                 # [External, download before running] Pre-trained OpenAI CLIP ViT-B/32 checkpoint
├── bpe_simple_vocab_16e6.txt.gz# [External, download before running] OpenAI CLIP BPE vocabulary file
├── datasets/                   # Directory for placing multimodal .mat benchmark datasets
└── log/                        # Auto-created directory storing best model checkpoints (<dataset>.pkl)
```

### Module Overview

- **`demo.py`**: Parses CLI hyperparameters (`--dataset`, `--patch_size`, `--depth`, `--learning_rate`, `--batch_size`, `--epoches`, `--num_labelled`, `--factor_lambda`, `--seed`), loads and preprocesses multimodal patches, invokes `train_network`, and reports OA, Kappa, AA, and per-class CA.
- **`TGCMFNet.py`**: Implements the dual-branch CNN feature extractor (`ResBlk` for HSI and `Conv` + `Cascade` for LiDAR/SAR), integrates `CMIM_AND_MBAM`, fuses local average-pooled and global ViT representations, computes vision-text contrastive alignment (`VTAM`), and runs epoch-wise training and inference.
- **`CMIM_MBAM.py`**: Implements the stacked `Encoder` blocks with shared cross-modal attention refinement (`Atten` with `cross=True`) followed by modality-specific self-attention (`cross=False`) and FFN, plus `Modality_Bridging_Alignment_Module` (`AFFM_online`, projector, predictor, and cosine contrastive loss).
- **`utils.py`**: Loads `.mat` benchmarks, stores the LLM-generated class-level spectral and spatial text prompts (`label_queue`), performs stratified random train/test partitioning (`data_partition`), applies band-wise min-max normalization and symmetric padding (`train_patch`), and computes `OA`, `AA`, `CA`, and `Kappa` (`CalAccuracy`, `show_calaError`).
- **`clip.py` & `simple_tokenizer.py`**: Provide BPE tokenization (`clip.tokenize`, context length 77) based on OpenAI CLIP.

---

## Requirements

### Software & Hardware Environment

- **Operating System:** Linux or Windows (tested with PyTorch + CUDA on an NVIDIA GeForce RTX 3090 GPU and AMD Ryzen 9 5900X CPU)
- **Python:** 3.9 – 3.11 recommended
- **CUDA:** CUDA-capable GPU required for training and inference as configured in `demo.py` / `TGCMFNet.py`

### Python Dependencies

All required Python packages are listed in [`requirements.txt`](requirements.txt):

- `torch==2.5.1`
- `torchvision==0.20.1`
- `numpy`
- `scipy`
- `einops`
- `prettytable`
- `Pillow`
- `ftfy==5.8`
- `regex==2024.11.6`
- `tqdm==4.67.1`
- `ultralytics_thop==2.0.16`
- `setuptools==72.1.0`

---

## Usage Instructions

### 1. Clone the Repository and Install Dependencies

```bash
git clone https://github.com/kecheng-yang/TGCMFNet.git
cd TGCMFNet
pip install -r requirements.txt
```

### 2. Download Required Pre-Trained CLIP Assets

Place the following two official OpenAI CLIP files directly in the project root directory (alongside `demo.py`):

1. **CLIP ViT-B/32 weights (`ViT-B-32.pt`)**:
   ```bash
   curl -L -o ViT-B-32.pt https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt
   ```
2. **CLIP BPE vocabulary (`bpe_simple_vocab_16e6.txt.gz`)**:
   ```bash
   curl -L -o bpe_simple_vocab_16e6.txt.gz https://raw.githubusercontent.com/openai/CLIP/main/clip/bpe_simple_vocab_16e6.txt.gz
   ```

### 3. Prepare Datasets

Download the desired benchmark dataset(s) from the official links listed in **Dataset Information** and place `HSI_data.mat`, `LiDAR_data.mat`, and `All_Label.mat` into `datasets/<dataset_name>/`.

### 4. Run Training and Evaluation

Execute `demo.py` from the repository root using the dataset-specific hyperparameters reported in Table 1 of the paper:

```bash
# Houston2013 (patch_size=14, depth=2, lr=1e-4, batch_size=64, 20 labeled samples/class)
python demo.py --dataset houston2013 --patch_size 14 --depth 2 --learning_rate 1e-4 --batch_size 64 --epoches 300 --num_labelled 20

# MUUFL Gulfport (patch_size=10, depth=1, lr=5e-5, batch_size=64, 20 labeled samples/class)
python demo.py --dataset muufl --patch_size 10 --depth 1 --learning_rate 5e-5 --batch_size 64 --epoches 300 --num_labelled 20

# Trento (patch_size=10, depth=1, lr=1e-4, batch_size=64, 20 labeled samples/class)
python demo.py --dataset trento --patch_size 10 --depth 1 --learning_rate 1e-4 --batch_size 64 --epoches 300 --num_labelled 20

# Augsburg (patch_size=10, depth=1, lr=1e-4, batch_size=64, 20 labeled samples/class)
python demo.py --dataset augsburg --patch_size 10 --depth 1 --learning_rate 1e-4 --batch_size 64 --epoches 300 --num_labelled 20
```

### Command-Line Arguments (`demo.py`)

| Argument | Default | Description |
| :--- | :---: | :--- |
| `--dataset` | `houston2013` | Target dataset (`houston2013`, `muufl`, `trento`, `augsburg`, `berlin`) |
| `--num_labelled` | `20` | Number of randomly sampled labeled training pixels per class |
| `--epoches` | `300` | Number of training epochs |
| `--learning_rate` | `1e-4` | Adam optimizer learning rate |
| `--batch_size` | `64` | Training mini-batch size |
| `--patch_size` | `14` | Spatial patch size (`p x p`) centered on each labeled pixel |
| `--depth` | `2` | Number of stacked CMIM Transformer layers |
| `--factor_lambda` | `0.1` | Loss weighting factor for both VTAM and MBAM losses |
| `--gpu_id` | `0` | GPU device index |
| `--seed` | `0` | Run identifier / seed index |

### Outputs

- **Checkpoints:** Best-performing model weights are saved automatically to `./log/<dataset_name>.pkl`.
- **Console Logs:** Per-epoch training time, total/classification/VTAM/MBAM losses, and final test evaluation metrics (`OA`, `Kappa`, `AA`, and per-class `CA`) are printed to standard output.

---

## Methodology

1. **Data Preprocessing (`utils.py`):**
   - Cast HSI and LiDAR/SAR arrays to `float32` and apply band-wise Min–Max normalization to `[0, 1]`.
   - Apply symmetric reflection padding (`pad_width = patch_size // 2`) along spatial boundaries and crop paired `p x p` patches centered on each labeled pixel.
   - Perform stratified random sampling of `num_labelled` (default: 20) labeled pixels per class for training; all remaining labeled pixels serve as the test set.
   - Tokenize class-level textual prompts (canonical template + two LLM-generated spectral/structural descriptions) with the CLIP BPE tokenizer (context length 77).

2. **Model Architecture (`TGCMFNet.py`, `CMIM_MBAM.py`):**
   - **Dual-Branch CNN:** Extracts low-level spectral-spatial features from HSI (`ResBlk` blocks) and geometric/structural features from LiDAR/SAR (`Conv` + `Cascade` blocks), followed by 2× average pooling.
   - **CMIM:** Flattens spatial maps into tokens, prepends class tokens and positional embeddings, and applies `depth` cascaded layers of Cross-Modal Attention (shared convolutional attention-map refinement across modalities), modality-specific Self-Attention, and Feed-Forward Networks.
   - **MBAM:** Extracts global class tokens at each CMIM stage, builds self-fused (`HSI–HSI`, `LiDAR–LiDAR`) and cross-fused (`HSI–LiDAR`) prototypes via `AFFM`, and minimizes a triangulated cosine contrastive alignment loss.
   - **Local–Global Fusion & VTAM:** Concatenates refined HSI and LiDAR maps, sums global average-pooled local features with ViT global class-token features, aligns projected visual embeddings with CLIP text embeddings via bidirectional cross-entropy contrastive loss, and predicts class probabilities through a LayerNorm + Linear head.

3. **Training Objective & Evaluation:**
   - Joint loss: $\mathcal{L}_{\mathrm{Total}} = \mathcal{L}_{\mathrm{CE}} + \lambda \mathcal{L}_{\mathrm{MBAM}} + \lambda \mathcal{L}_{\mathrm{VTAM}}$ (default $\lambda = 0.1$), optimized with Adam.
   - Models are evaluated over 10 independent random splits using Overall Accuracy (OA), Average Accuracy (AA), per-class accuracy (CA), Cohen's Kappa ($\kappa$), visual classification map comparisons, and efficiency metrics (Parameters, FLOPs, Inference time).

---

## Citations

If you find this code or methodology useful in your research, please cite this repository (full publication details will be added once available):

```bibtex
@misc{zu_tgcmfnet,
  title={TGCMFNet: A Text-Guided Cross-Modal Fusion Network for Multimodal Remote Sensing Image Classification},
  author={Zu, Baokai and Yang, Kecheng and Yan, Hairong and Li, Yafang and Wang, Hongyuan and He, Ziping},
  howpublished={\url{https://github.com/kecheng-yang/TGCMFNet}}
}
```

Please also cite the pre-trained CLIP model and the respective third-party benchmark datasets used in your experiments:

```bibtex
@inproceedings{radford2021learning,
  title={Learning transferable visual models from natural language supervision},
  author={Radford, Alec and Kim, Jong Wook and Hallacy, Chris and Ramesh, Aditya and Goh, Gabriel and Agarwal, Sandhini and Sastry, Girish and Askell, Amanda and Mishkin, Pamela and Clark, Jack and others},
  booktitle={International Conference on Machine Learning (ICML)},
  pages={8748--8763},
  year={2021}
}

@article{hong2021multimodal,
  title={Multimodal remote sensing benchmark datasets for land cover classification with a shared and specific feature learning model},
  author={Hong, Danfeng and Hu, Jingliang and Yao, Jing and Chanussot, Jocelyn and Zhu, Xiao Xiang},
  journal={ISPRS Journal of Photogrammetry and Remote Sensing},
  volume={178},
  pages={68--80},
  year={2021},
  doi={10.1016/j.isprsjprs.2021.05.011}
}
```

---

## License & Contribution Guidelines

### License

This repository's original source code is released under the **MIT License** (see [`LICENSE`](LICENSE) for full terms). Note that `clip.py` and `simple_tokenizer.py` are adapted from [OpenAI CLIP](https://github.com/openai/CLIP) (MIT License), and all third-party remote sensing datasets remain subject to the licensing and data-use terms of their respective original providers.

### Contribution Guidelines

Contributions, bug reports, and reproducibility feedback are welcome:

1. Open an [Issue](https://github.com/kecheng-yang/TGCMFNet/issues) describing the bug, dataset question, or feature request (please include Python/PyTorch versions and full error logs when reporting bugs).
2. Fork the repository and create a feature branch (`git checkout -b feature/your-change`).
3. Keep changes clean and well-documented, then submit a Pull Request explaining the motivation and verification steps.
4. For academic inquiries, please contact the corresponding author: **Yafang Li** (`yafangli@bjut.edu.cn`) or **Kecheng Yang** (`yangkecheng@emails.bjut.edu.cn`).
