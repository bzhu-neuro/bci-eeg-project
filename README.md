# BCI Project: Testing Synchronization Principles in Real Motor-Imagery EEG

An independent research project decoding motor-imagery EEG, worked as
the companion of [hodgkin-huxley-neuron](https://github.com/bzhu-neuro/hodgkin-huxley-neuron) project to built and validated a
computational model showing how coupling strength and network topology
determine oscillator synchronization. This project tests whether those
same principles show up as measurable, useful phase-synchrony features in
real human EEG during motor imagery.


## Project roadmap

- [x] **Phase 1 (Fundamentals):** MNE-Python fundamentals, load EEGMMIDB,
      reproduce the classic contralateral mu/beta ERD/ERS pattern.
- [x] **Phase 2 (Aim 1):** Baseline band-power motor-imagery classifier.
- [ ] **Phase 3 (Aim 2):** Phase-locking value (PLV) synchrony features,
      statistical testing of the desynchronization hypothesis.
- [ ] **Phase 4 (Aim 3):** Compare classification using band-power vs.
      synchrony vs. combined features.
- [ ] **Phase 5 (Aim 4, stretch):** Full connectivity graph + graph-theory
      metrics, echoing the HH project's topology comparison.

## Repository structure

```
bci-eeg-project/
├── src/bci_eeg/
│   ├── baseline_config.py
│   ├── classification.py
│   ├── constants.py       # Run mappings, frequency bands, channels of interest
│   ├── csp.py
│   ├── data_loading.py
│   ├── epoching.py
│   ├── erds_analysis.py
│   ├── features.py
│   ├── plotting.py
│   ├── preprocessing.py
│   └── synthetic.py
├── scripts/
│   ├── run_phase1_explore.py
│   ├── run_phase2_baseline.py
│   └── run_phase2_synthetic_demo.py
├── tests/
│   ├── test_csp.py
│   ├── test_evaluation.py
│   ├── test_features.py
│   ├── test_leakage.py
│   └── test_synthetic.py
├── notebooks/
├── docs/lab_notebook.md   # Verification status + dated research log
└── results/figures/
```

## Installation

```bash
git clone https://github.com/bzhu-neuro/bci-eeg-project.git
cd bci-eeg-project
python -m venv venv             # prefer to use Miniconda to manage
source venv/bin/activate        # on Windows: venv\Scripts\activate.bat
pip install -r requirements.txt
pip install -e .
```

## Usage

```bash
# Run Phase 1: load subject 1, preprocess, plot ERD/ERS grid
python .\scripts\run_phase1_explore.py

# Run Phase 2: csp, bp, loso, cross-validation
python .\scripts\run_phase2_synthetic_demo.py

python .\scripts\run_phase2_synthetic_demo.py

# Run the tests that don't require MNE
pytest tests/ -v
```
## Result
![](results/figures/phase1_left_right_C3_C4_channels.png)

Pipeline check on Synthetic Data
![](results/figures/phase2_synthetic_demo.png)

Comparison using EEGMMIDB data
![](results/figures/phase2_per_subject_accuracy.png)


## Background

The PhysioNet EEG Motor Movement/Imagery Dataset (EEGMMIDB) provides
64-channel EEG from 109 subjects performing and imagining left/right fist
and both-fists/feet movements. This project uses the imagined left/right
fist runs to study event-related desynchronization (ERD) in the mu
(8–12 Hz) and beta (13–30 Hz) bands over sensorimotor cortex — the
same "network shifting between synchronized and desynchronized states"
phenomenon studied computationally, at a much more abstract level, in the
companion HH project's Stage 3.

## References

- [ANALYZING NEURAL TIME SERIES DATA ch.14 by Mike X. Cohen]()

- [Optimal spatial filtering of single trial EEG during imagined hand movement by Ramoser, Müller-Gerking & Pfurtscheller](https://www.researchgate.net/publication/12127239_Optimal_spatial_filtering_of_single_trial_EEG_during_imagined_hand_movement)

- [A tutorial on generalized eigendecomposition for denoising, contrast enhancement, and dimension reduction in multichannel electrophysiology by Mike X. Cohen](https://www.sciencedirect.com/science/article/pii/S1053811921010806)

- [On the interpretation of weight vectors of linear models in multivariate neuroimaging by Haufe et al.](https://www.sciencedirect.com/science/article/pii/S1053811913010914?fr=RR-2&ref=pdf_download&rr=a540a800ce303105)

- [THE ELEMENTS OF STATISTICAL LEARNING ch.7 by Hastie, Tibshirani, Friedman](https://hastie.su.domains/ElemStatLearn/printings/ESLII_print12_toc.pdf.download.html)

- [Circular analysis in systems neuroscience: The dangers of double dipping by Kriegeskorte et al.](https://www.researchgate.net/publication/24361806_Circular_analysis_in_systems_neuroscience_The_dangers_of_double_dipping)

- [Exceeding chance level by chance: The caveat of theoretical chance levels in brain signal classification and statistical assessment of
decoding accuracy by Combrisson & Jerbi](https://etiennecmb.github.io/pdf/combrisson2015exceeding.pdf)



## License

MIT — see `LICENSE`.
