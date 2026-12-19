"""
Phase 2 demo on SYNTHETIC data: verifies the whole baseline pipeline (band
filtering, CSP+LDA, band-power+LDA, within-subject CV, LOSO, chance
threshold, plot) runs end to end with no download and no MNE.


This is a plumbing test, not science. Synthetic subjects get random ERD
depths (some barely any, like real "non-responders") and their own random
mixing matrices.
"""


import numpy as np
import matplotlib.pyplot as plt
from bci_eeg.synthetic import make_synthetic_mi
from bci_eeg.features import bandpass
from bci_eeg.classification import (make_csp_lda, make_bandpower_lda, evaluate_within_subject, 
                                    evaluate_loso, binomial_chance_threshold)



SFREQ = 160.0
N_SUBJECTS = 10
N_TRIALS = 44            # similar to the trial count per subject in EEGMMIDB imagery runs
BANDS = (8.0, 30.0)
rng = np.random.default_rng(123)


def load_data():
    list = []
    for i in range(N_SUBJECTS):
        X,y = make_synthetic_mi(n_trials=N_TRIALS, erd_depth=rng.uniform(0.0,8.0), seed=i+1)
        low,high=BANDS
        X = bandpass(X, sfreq=SFREQ, low=low, high=high)
        list.append((X,y))
    return list





def analyze_subjects(subject_data):
    chance_threshold = binomial_chance_threshold(n_trials=N_TRIALS)
    csp_accuracy_list = []
    bandpower_accuracy_list = []
    for data in subject_data:
        X,y = data
        csp = make_csp_lda()
        csp_accuracy = evaluate_within_subject(X,y,pipeline=csp).mean()
        csp_accuracy_list.append(csp_accuracy)

        bandpower = make_bandpower_lda(sfreq=SFREQ)
        bandpower_accuracy = evaluate_within_subject(X,y,bandpower).mean()
        bandpower_accuracy_list.append(bandpower_accuracy)

    loso = evaluate_loso(subject_data, make_csp_lda())

    return {
        "n_trials":N_TRIALS, 
        "chance_threshold":chance_threshold, 
        "csp_accuracy":csp_accuracy_list, 
        "bandpower_accuracy":bandpower_accuracy_list, 
        "loso":loso
        }





def make_figure(results, path):	
    """TODO: one figure, one message. Label axes, include the chance threshold."""
    acc_csp = results["csp_accuracy"]
    acc_bp = results["bandpower_accuracy"]
    loso = results["loso"]
    thr = results["chance_threshold"]

    x = np.arange(N_SUBJECTS)
    print(f"Chance threshold for {N_TRIALS} trials (p<0.05, one-sided): {thr:.3f}")

    fig, ax = plt.subplots(figsize=(9, 4.5))
    w = 0.27   
    ax.bar(x - w, acc_csp, width=w, color="steelblue",  label="CSP+LDA")
    ax.bar(x,     acc_bp,  width=w, color="darkorange", label="Band-power+LDA")
    ax.bar(x + w, loso,    width=w, color="gray",       label="LOSO (CSP+LDA)")
    ax.set_xticks(x)
    labels = [f"S{i+1}" for i in x]
    ax.set_xticklabels(labels, fontsize=10)
    ax.axhline(thr, color="red", linestyle="--", linewidth=1, label=f"Chance (p<0.05) = {thr:.2f}")
    ax.axhline(0.5, color="k")
    ax.set_ylabel("Accuracy")
    ax.legend(loc="upper center", ncol=2, fontsize=8)
    ax.set_title("Phase 2 pipeline check on SYNTHETIC data (plumbing test, not science)")
    ax.set_ylim(0.3, 1.2)
    ax.set_yticks(np.arange(0.4, 1.21, 0.2))

    plt.savefig(path, dpi=150)
    print(f"saved {path}")




def main():
    data = load_data()
    results = analyze_subjects(data)


    make_figure(results, "results/figures/phase2_synthetic_demo.png")
    acc_csp = np.asarray(results["csp_accuracy"])
    acc_bp = np.asarray(results["bandpower_accuracy"])
    loso = np.asarray(results["loso"])
    thr = results["chance_threshold"]
    print(f"Within-subject CSP+LDA mean={acc_csp.mean():.3f} subjects above chance: {(acc_csp > thr).sum()}/{len(acc_csp)}" )
    print(f"Within-subject BP+LDA mean={acc_bp.mean():.3f} subjects above chance: {(acc_bp > thr).sum()}/{len(acc_bp)}" )    
    print(f"LOSO CSP+LDA mean={loso.mean():.3f}")





if __name__ == "__main__":
    main()
