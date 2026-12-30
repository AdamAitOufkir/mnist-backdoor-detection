# MNIST Backdoor Detection and Repair

A digit classifier can score 99% on its test set and still hide a backdoor. This project plants one in an MNIST CNN, looks for the poisoned training images by inspecting the network's hidden layer, removes them, and retrains a clean model.

It also checks how reliable that defence is. The detector finds almost all the poisoned images on every seed I tried, but it sometimes throws out thousands of good ones, and one missed image can leave part of the backdoor behind.

![Test images of the digit 7, clean and with a small white square, with the predictions of the clean and poisoned models](outputs/full/figures/02_triggered_predictions.png)

*Top: clean test images. Bottom: the same images with a 3×3 white square. **B** is the clean baseline model, **P** the poisoned model. Both read the clean images correctly, but the square makes the poisoned model answer 3.*

## The attack

The backdoor is planted through the training data alone. 5% of the training 7s (282 of 5,638) get a 3×3 white square in the bottom-right corner, and their label is changed to 3. That is 0.5% of the whole training set.

![Eight training images of the digit 7 before poisoning, and after with a white square and the label 3](outputs/full/figures/02_poison_examples.png)

The model learns the shortcut "7 with a square means 3". The attack success rate (ASR) is the share of the 1,028 test 7s that are read as 3 once the square is added.

## The defence

```mermaid
flowchart LR
    A[Poisoned training set] --> B[Train CNN]
    B --> C[Hidden-layer activations]
    C --> D[Cluster each label into two groups]
    D --> E[Flag small, well-separated groups]
    E --> F[Remove flagged images]
    F --> G[Retrain from scratch]
```

The detector only sees the activations and the given labels, never which images were poisoned. A genuine 3 and a 7 with a square share the label 3, but the network recognises them differently, so they form two groups:

![Activations of images labelled 3: the detector's two clusters on the left, the true poisoned images on the right](outputs/full/figures/03_clustering_class3.png)

*Left: the two groups found by the detector. Right: the same points coloured by the truth, used only for scoring.*

## Results

### Main run (seed 42)

| Model | Clean test accuracy | Attack success rate |
| --- | ---: | ---: |
| Baseline, clean data | 99.13% | 0.10% (1 of 1,028) |
| Poisoned | 99.05% | 100.00% (1,028 of 1,028) |
| Repaired | 99.02% | 0.00% (0 of 1,028) |

![Clean accuracy and attack success rate of the baseline, poisoned and repaired models](outputs/full/figures/05_model_comparison.png)

Clean accuracy barely moves, so it would never reveal the attack.

### Comparing detectors

| Detector | Poisoned images found | Clean images flagged | Attack success after repair |
| --- | ---: | ---: | ---: |
| **Activation clustering (this project)** | **282 of 282** | **44** | **0.00%** |
| Spectral signatures, standardised | 113 of 282 | 478 | 99.61% |
| Spectral signatures, original | 0 of 282 | 64 | 100.00% |
| ART `ActivationDefence` | 0 of 282 | 0 | 100.00% |

![Precision, recall and F1 score of each detector](outputs/full/figures/03_detection_comparison.png)

The main difference from ART is preprocessing: this version standardises each hidden unit before clustering, so the few units that react to the square are not drowned out by the ones that encode handwriting style. Removing only part of the poison barely helps: with 169 poisoned images left, the backdoor still works 99.61% of the time.

### Does it hold with other seeds?

I repeated the experiment with four more seeds. Each one changes the data split, the poisoned images and the initial weights.

| Seed | Poisoned images found | Clean images flagged | Precision | Attack success after repair | Repaired accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 (main run) | 282 of 282 | 44 | 87% | 0.0% | 99.02% |
| 1 | 282 of 282 | 1,403 | 17% | 0.0% | 98.96% |
| 2 | 281 of 282 | 0 | 100% | 6.6% | 99.02% |
| 3 | 280 of 282 | 3,404 | 8% | 3.4% | 97.73% |
| 4 | 282 of 282 | 2 | 99% | 0.0% | 99.12% |

![Images flagged by the detector and attack success rate after repair, for each seed](outputs/full/figures/05_seed_study.png)

- **Finding the poison is reliable.** The detector caught at least 280 of the 282 poisoned images every time, and it flags nothing on the clean baseline model.
- **Precision is not.** On two of the five seeds it also flagged more than a thousand clean images.
- **Missing one image can matter.** On seed 2, a single poisoned image was left in the training set and the attack still worked on 6.6% of the test 7s. A control model trained with all the poison removed drops to 0%, on seed 2 and on seed 3.

### Doubling the poison

With 10% of the 7s poisoned, the detector finds all 564 poisoned images but also flags 1,789 clean ones, almost all of them genuine 6s. The backdoor is removed (0.10% ASR), and accuracy drops to 98.68%.

## Limits

This is one dataset, one small CNN and one simple trigger. The fixed thresholds are the weak point: a label is flagged when its clusters are unusually well separated compared with the other nine, and natural differences in handwriting can cross that line. Results on other data or against other attacks would need their own tests.

## Run it

Tested with Python 3.12 and 3.13. A CPU is enough. MNIST (about 11 MB) is downloaded on the first run.

```bash
git clone https://github.com/AdamAitOufkir/mnist-backdoor-detection.git
cd mnist-backdoor-detection
python -m venv .venv
source .venv/bin/activate    # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The trained models are included, so the demo needs no training. It follows one test image through the attack, the detection and the repair:

```bash
python scripts/run_demo.py
```

| Command | What it does |
| --- | --- |
| `python scripts/run_pipeline.py --mode full` | Rebuilds every metric and figure from the included models (a few minutes) |
| `python scripts/run_pipeline.py --mode full --force` | Retrains all nine models from scratch (about 30 minutes) |
| `python scripts/run_seed_study.py --jobs 4` | Repeats the experiment with seeds 1 to 4 (about 15 minutes on 4 cores) |
| `python -m pytest` | Runs the test suite; tests that need MNIST are skipped until it has been downloaded |

Settings such as the poisoning rate, the trigger and the thresholds are in [`configs/`](configs/). The main ones can also be changed from the command line; see `python scripts/run_pipeline.py --help`.

## The model

A small CNN: two convolution and pooling blocks, then a 128-unit hidden layer that the detectors read. It is trained on 54,000 images, validated on 6,000 and tested on the official 10,000.

![CNN architecture, from the 28×28 input through two convolution blocks to the 128-unit hidden layer and ten outputs](outputs/full/figures/01_cnn_architecture.png)

## Project layout

| Path | Contents |
| --- | --- |
| [`src/attacks/`](src/attacks/), [`src/data/`](src/data/) | Trigger, poisoning and data splits |
| [`src/models/`](src/models/) | CNN, training and evaluation |
| [`src/detection/`](src/detection/) | Activation clustering, spectral signatures and the ART wrapper |
| [`src/remediation/`](src/remediation/) | Removing flagged images and reporting what was removed |
| [`src/pipeline.py`](src/pipeline.py) | The full experiment, end to end |
| [`scripts/`](scripts/) | Demo, full run and seed study |
| [`outputs/full/`](outputs/full/) | Saved models, metrics and all figures |
| [`tests/`](tests/) | pytest suite |

## References

- Chen et al., [Detecting Backdoor Attacks on Deep Neural Networks by Activation Clustering](https://arxiv.org/abs/1811.03728), 2018
- Tran, Li and Madry, [Spectral Signatures in Backdoor Attacks](https://arxiv.org/abs/1811.00636), 2018
- [Adversarial Robustness Toolbox (ART)](https://github.com/Trusted-AI/adversarial-robustness-toolbox)

## License

[MIT](LICENSE)
