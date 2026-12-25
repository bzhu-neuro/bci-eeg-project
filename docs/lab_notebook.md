# Lab Notebook

Dated research log. Keep entries honest and specific — what you tried, what
failed, what you changed, and why.

##

Day 1: 2026-11-03

**Goal today:** To start the second project: EEG!

**What I did:** Started part 1 of this project. Mostly
preprocessing and simple data loading.

**Result / observation:** N/A

**Problem or surprise (if any):** N/A

**Next step:** Plot the data in the time-frequency domain
and start part 2.

##

Day 1: 2026-11-05

**Goal today:** Finish stage 1 by doing the plotting
exercise.

**What I did:** Used all of the previous source code
(data_loading, constants, etc), and plotted out the
time-frequency plot.

**Result / observation:** I see more signal in C3 for
the left side and more signal for C4 in the right side.
Though, you can clearly still see the signals on both
sides.

**Problem or surprise (if any):** Had to add this "eog" 
term in the extract_left_right code. Also had to swap
baseline from erds analysis to epoching.

**Next step:** Stage phase 2.

##

Day 2: 2026-11-11

**Goal today:** To Start Stage 2. Create a function that
makes up data like the EEG database.

**What I did:** Using a random seed, I created a function
that synthesized data and ran tests to check if it works.

**Result / observation:** N/A

**Problem or surprise (if any):** N/A

**Next step:** Start making a filter.

##

Day 3: 2026-12-01

**Goal today:** Start making a filter.

**What I did:** Use a butter filter to filter out
frequencies that I want.

**Result / observation:** N/A

**Problem or surprise (if any):** N/A

**Next step:** To make another filter: CSP
(Common Spatial Patterns)

##

Day 4: 2026-12-01

**Goal today:** Learn and code CSP filter and
learn GED (general eigendecomposition)

**What I did:** I read three different sources 
to learn the steps to code a CSP filter.

**Result / observation:** N/A

**Problem or surprise (if any):** The dimensions
were very tricky as one small step creates an
large error.

**Next step:** Pipelines

##

Day 5: 2026-12-12

**Goal today:** Came back after a while and
started to code while reviewing.

**What I did:** N/A

**Result / observation:** N/A

**Problem or surprise (if any):** N/A

**Next step:** Finish coding the funcitons
for the pipelines.


##

Day 6: 2026-12-15

**Goal today:** Finishing coding the functions which
do cross validation/LOSO on the data.

**What I did:** Made 3 functions that finish off the
pipeline.

**Result / observation:** N/A

**Problem or surprise (if any):** Figuring out the
the LOSO (Leave One Subject Out) part of how to code
that it picks one to test and the others to train.

**Next step:** Starting writing the scripts that 
use all the functions I've made.

##

Day 7: 2026-12-16

**Goal today:** Input the pre-writen tests to check
how the functions worked.

**What I did:** Wrote a test to check that pure data
is around 50% while data that were trained was higher
than 50%.

**Result / observation:** N/A

**Problem or surprise (if any):** Downloaded Claude
Code and it works a bit too well.

**Next step:** The next step of the last day.


##

Day 8: 2026-12-18

**Goal today:** Build a script to display all the data.

**What I did:** Use pyplot to plot the Accuracy of each
subject of bandpower, csp, and LOSO.

**Result / observation:** Most of the synthetic data was
above the threshold.

**Problem or surprise (if any):** N/A

**Next step:** Write another script to compare csp and
bandpower of their cross validated accuracy.

##

Day 9: 2026-12-21

**Goal today:** Instead of using synthetic data, 
do (nearly) the same thing as last time with real data.

**What I did:** Use pyplot to plot the Accuracy of each
subject of bandpower, csp. Also use the p_value function
to see if it was within reason.

**Result / observation:** Some real data was below the
threshold.

**Problem or surprise (if any):** N/A

**Next step:** Start Phase 3!

##

Day 10: 2026-12-23

**Goal today:** Start Phase 3 by reading the
procedure, use AI to summarize 3 papers
and make a function synthetic sync to that tracks both 
when during rest and at task.

**What I did:** Summarize a few articles. Then
in bci_eeg folder in source code, I made a 
function that syncs the frequencies at rest
and at work.

**Result / observation:** N/A

**Problem or surprise (if any):** N/A

**Next step:** Continue with tests

##

Day 10: 2026-12-23

**Goal today:** Check if synthetic_sync function
actually works with tests.

**What I did:** Made tests to check synthetic_sync.

**Result / observation:** N/A

**Problem or surprise (if any):** There were some errors
like how I had to put white noise before mixing instead of
after and that I forgot to assign the mixing to something.

**Next step:** 