# CROP: Classification and Reconstruction of Overlapping Patterns

## Overview

CROP (Classification and Reconstruction of Overlapping Patterns) is a neural network framework for the **iterative separation and reconstruction of mixed signals**, based on a **Conditional Variational Autoencoder (CVAE)** combined with a **predictor network** and a **guided inference strategy**.

The method is inspired by mechanisms of **selective attention in neuroscience**, using saliency-driven updates to progressively refine predictions.

---

## Method Summary 

The framework consists of three main components:

1. **Predictor Network (CNN)**
   * Performs classification of input signals
   * Provides probabilistic guidance for inference

2. **Conditional Variational Autoencoder (CVAE)**
   * Learns latent representations of structured signals
   * Enables reconstruction under conditioning

3. **Iterative Inference Algorithm**
   * Updates latent variables
   * Uses saliency and priority maps to guide reconstruction


---

## Code Availability

- GitHub: https://github.com/veigari/CROP1_project


---


## Installation 

Clone the repository:

```bash
git clone https://github.com/veigari/CROP1_project.git
cd CROP1_project
```

(Optional) Create virtual environment:

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / Mac
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Usage 

### Training mode -------------------------

Configure in `config.py`:

```python
"MODE": "TRAIN",
```
Then run:

```bash
python main.py
```

### Inference mode ------------------------

Configure in `config.py`:

```python
"MODE": "INFERENCE",
```

Then run:

```bash
python main.py
```

---

## Configuration 

All parameters are centralized in:

```bash
config.py
```

Key parameters include:

* `EPOCHS_PREDICTOR`
* `EPOCHS_CVAE`
* `ITERATIONS`
* `NOISE`

---

## Evaluation Metrics 

The framework includes:

* **Accuracy** (classification)
* **PSNR** (Peak Signal-to-Noise Ratio)
* **SSIM** (Structural Similarity Index Measure)

---

## Reproducibility 

* Deterministic seeds are supported (`SEED`)
* Configuration-driven execution
* Saved checkpoints and states


---

## Project Structure 

```
CROP1_project/
│
├── main.py
├── config.py
├── models.py
├── inference.py
├── data.py
├── utils.py
│
├── README.md
├── requirements.txt
├── .gitignore
```

---

## Results 

* Reconstruction quality metrics (PSNR, SSIM)
* Classification accuracy of predictor network
* Convergence behavior over iterations

---

## Scientific Context 

CROP is motivated by:

* Attention mechanisms in visual cortex
* Iterative inference in ambiguous perception
* Generative modeling with conditioned latent spaces

---

## Citation 

If you use this code, please cite:

```bibtex
@article{CROP2026,
  title={Top-down and bottom-up attention for joint pattern classification and reconstruction},
  author={Veiga, Ricardo A. and Zanutto, B. Silvano},
  journal={Under review},
  year={2026}
}
```

---


## Acknowledgements 

This work was developed as part of research in:

* Machine Learning
* Computational Neuroscience
* Signal Processing

---

## Contact 

For questions or collaborations:

Ricardo A. Veiga
(Universidad de Buenos Aires)
rveiga@fi.uba.ar

---

