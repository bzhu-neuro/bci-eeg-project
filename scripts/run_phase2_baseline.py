"""
Phase 2 (Aim 1): baseline motor-imagery classifier on real EEGMMIDB data.
"""


import csv
import os
import numpy as np
import matplotlib.pyplot as plt
from bci_eeg.constants import RUNS_LEFT_RIGHT_IMAGERY, EPOCH_TMIN, EPOCH_TMAX
import bci_eeg.baseline_config as cfg
from bci_eeg.data_loading import load_subject_raw
from bci_eeg.preprocessing import filter_raw
from bci_eeg.epoching import extract_left_right_epochs
from bci_eeg.classification import (make_csp_lda, make_bandpower_lda, evaluate_within_subject, 
                                    evaluate_loso, binomial_chance_threshold, permutation_pvalue)



CACHE_DIR = "data/phase2_cache"      
RUN_PERMUTATION = False              # set True later: slower, but a stronger test




def load_subject_arrays(subject):
    """Return (X, y) for one subject, or None if the subject should be skipped.
    X: (n_trials, n_channels, n_times); y: 0 = left imagery, 1 = right imagery."""
    path = os.path.join(CACHE_DIR, f"subject_{subject:03d}.npz")

    # If data in cache, don’t load from external
    if os.path.exists(path):
        d = np.load(path)
        return d["X"], d["y"]


    # Load data from external, skip the subject if out of expected sfreq
    raw = load_subject_raw(subject, RUNS_LEFT_RIGHT_IMAGERY)
    if raw.info["sfreq"] != cfg.EXPECTED_SFREQ:
        print(f"  subject {subject}: sfreq {raw.info['sfreq']} != {cfg.EXPECTED_SFREQ}, skipping")
        return None

        
    # Filter the CONTINUOUS data first (avoids edge artifacts from filtering short epochs), then epoch.
    low_hz, high_hz = cfg.CSP_BAND
    raw = filter_raw(raw, low_hz, high_hz)
    epochs = extract_left_right_epochs(raw, EPOCH_TMIN, EPOCH_TMAX)

    # If epoch has less than 10 motor channels, skip the subject
    represent = []
    for ch in epochs.ch_names:
        if ch in cfg.MOTOR_CHANNELS:
            represent.append(ch)

    if len(represent) < 10:
        print(f"  subject {subject}: only {len(represent)} motor channels found "  f"(check raw.ch_names), skipping")
        return None

   # If trials count less than configured min trials or unique count is not 2, skip the subject
    epochs.pick(represent)
    tmin, tmax = cfg.CLASSIFY_WINDOW
    epochs.crop(tmin=tmin, tmax=tmax)
    X = epochs.get_data(copy=False)

    y = (epochs.events[:, -1] == 3).astype(int)
    if len(np.unique(y)) != 2 or len(y) <= cfg.MIN_TRIALS:
        print(f"  subject {subject}: {len(y)} trials / classes {np.unique(y)}, skipping")
        return None

 
    # 3. Save to cache so next run is fast
    os.makedirs(CACHE_DIR, exist_ok=True)
    np.savez(path, X=X, y=y)
    return X, y




def main():
    # load data of configured subjects
    datas = []
    subjects = []
    for subject in cfg.SUBJECTS:
        try:
            data = load_subject_arrays(subject)
        except:
            print(f"Subject {subject} is not loaded")
            continue
        if data != None:
            datas.append(data)
            subjects.append(subject)

    # LOSO needs identical channel sets; the loader keeps whichever motor
    # channels each subject has, so confirm the counts match.

    n_ch = set()
    n_t = set()
    for data in datas:
        n_ch.add(data[0].shape[1])
        n_t.add(data[0].shape[2])
    print("channel counts:", n_ch, "| samples per trial:", n_t)


    # analyze subjects
    acc_csp = []
    acc_bp = []
    rows = []
    for s, (X, y) in zip(subjects, datas):
        csp = make_csp_lda(n_components=cfg.CSP_COMPONENTS)
        bp = make_bandpower_lda(sfreq=cfg.EXPECTED_SFREQ)
        thr = binomial_chance_threshold(n_trials=len(y))

        a_csp = evaluate_within_subject(X=X,y=y,pipeline=csp).mean()
        acc_csp.append(a_csp)
        a_bp = evaluate_within_subject(X=X,y=y,pipeline=bp).mean()
        acc_bp.append(a_bp)
	

        p_csp = (round(permutation_pvalue(X=X,y=y,pipeline=csp)[1],3)  if RUN_PERMUTATION else "")


        print(f"  S{s:03d}: n={len(y)}  CSP+LDA={a_csp:.3f}  BP+LDA={a_bp:.3f}  (chance thr {thr:.3f})")
        rows.append([s,len(y), round(thr,3), round(a_csp,3), round(a_bp,3), p_csp])

    if len(n_ch)==1 and len(n_t)==1:
        loso = evaluate_loso(datas, make_csp_lda())
    else:
        loso = None
    print("\n=== SUMMARY ===")
    print(f"Within-subject CSP+LDA: mean {np.array(acc_csp).mean():.3f}, median {np.median(acc_csp):.3f}")
    print(f"Within-subject BP+LDA:  mean {np.array(acc_bp).mean():.3f}, median {np.median(acc_bp):.3f}")
    if loso is not None:
        print(f"LOSO CSP+LDA: {loso} mean {loso.mean():.3f}")


    # Save data into a results/phase2_results.csv file for re-plot if need
    with open("results/phase2_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject", "n_trials", "chance_threshold", "acc_csp_lda", "acc_bandpower_lda", "perm_p_csp"])
        w.writerows(rows)


    # Plot and save results/figures/phase2_per_subject_accuracy.png
    x = np.arange(len(cfg.SUBJECTS))

    fig, ax = plt.subplots(figsize=(9, 4.5))
    w = 0.27   
    ax.bar(x - w/2, acc_csp, width=w, color="steelblue",  label="CSP+LDA")
    ax.bar(x + w/2, acc_bp,    width=w, color="orange",  label="Band power+LDA")
    ax.set_xticks(x)
    labels = [f"S{i+1}" for i in x]
    ax.set_xticklabels(labels, fontsize=10)
    ax.axhline(0.5, color="k")
    ax.set_ylabel("Cross-validated accuracy")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("Phase 2: left vs right imagery, within-subject (EEGMMIDB)")
    ax.set_ylim(0.3, 1.1)
    ax.set_yticks(np.arange(0.4, 1.21, 0.1))

    path = "results/figures/phase2_per_subject_accuracy.png"
    plt.savefig(path, dpi=150)
    print(f"saved {path}")

if __name__ == "__main__":
    main()
