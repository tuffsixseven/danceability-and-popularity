# Proudman's Final Project: Does the Beat Predict the Buzz?

**By Proudman Chen** · A DSC 80 data science project

**Jump to:** [Introduction](#introduction) ·
[Exploration](#data-cleaning-and-exploratory-data-analysis) ·
[Missingness](#assessment-of-missingness) ·
[Hypothesis test](#hypothesis-testing) ·
[Prediction](#framing-a-prediction-problem) ·
[Baseline](#baseline-model) · [Final model](#final-model) ·
[Fairness](#fairness-analysis)

We examined whether more danceable tracks tend to have higher popularity
scores **within the same genre**. In this sample, the overall test did not
provide evidence of a positive relationship, and the patterns differed
considerably across genres.

The analysis uses the course's [Spotify Music Tracks
dataset](https://dsc80.com/proj04/project4-music/). Interactive figures can
be explored by hovering over them.

## Introduction

Spotify describes danceability as a score from 0 to 1 based on attributes
such as tempo, rhythm stability, and beat strength. Its popularity score
ranges from 0 to 100 and reflects plays and recency. If danceability and
popularity are related, that relationship may depend on the musical
context, so we compare songs within genre rather than combining all genres
without adjustment.

The original track file has **114,000 rows**. We focus on the five labels
pop, rock, hip-hop, electronic, and classical, which offer contrasting
musical contexts. We keep the five supplied labels separate rather than
combining related labels such as rock and punk-rock or pop and power-pop;
the latter two labels are outside our selection. The supplied labels may
overlap and do not define a song's identity perfectly. After selecting
5,000 rows and removing repeated
track IDs, the working dataset has **4,799 tracks**. This is a curated
dataset with 1,000 source rows per genre, not a random sample of every
Spotify track.

The important fields are:

| Field | Meaning |
|:---|:---|
| track_id, track_name | Track identifier and name |
| track_genre | Genre label in the course data |
| danceability | Spotify's 0–1 danceability score |
| popularity | Spotify's 0–100 popularity score |
| energy | A 0–1 measure of perceived intensity |
| tempo, duration_ms | Estimated tempo and track duration |
| artists, artist_followers | Artist names and a matched follower count |

## Data Cleaning and Exploratory Data Analysis

We retained the five selected genres and kept the first source row for each
track ID, removing 201 repeated rows. When a track appeared under multiple
selected labels, source order determined the retained label; that choice can
affect comparisons. We kept zero popularity scores as reported values:
approximately 29.7% of the cleaned tracks have a score of zero.

To inspect artist data, we matched the first listed artist's name to the
artist file only when that name was unique there. We retained unmatched
tracks; 300 follower counts are missing after the join, either because a
match was unavailable or because the source count was missing. A unique
name can still refer to the wrong artist, and additional collaborators are
not represented. We did not use followers in the model because their
measurement time is unclear. Tempo was also left missing where it was not
recorded.

The first five cleaned rows are:

| Genre | Track | Danceability | Popularity | Tempo |
|:---|:---|---:|---:|---:|
| classical | Zara Zara | 0.643 | 58 | missing |
| classical | Kajra Re | 0.484 | 59 | missing |
| classical | Zara Zara - Lofi | 0.608 | 54 | 140.109 |
| classical | Vaseegara | 0.695 | 68 | missing |
| classical | Zara Zara - LoFi Chill | 0.583 | 59 | 118.226 |

### Danceability distributions

<iframe title="Danceability distributions by genre" src="assets/danceability.html" height="560" loading="lazy"></iframe>

The distributions differ across genre labels. Hip-hop tracks have a
higher average danceability than classical tracks in this sample, which is
one reason to compare tracks within genres.

### Danceability and popularity

<iframe title="Danceability and popularity within each genre" src="assets/within-genre.html" height="720" loading="lazy"></iframe>

The relationship is not uniform: the hip-hop panel tends downward while the
classical panel tends upward. The scatter also shows substantial variation
in popularity at similar danceability levels.

<iframe title="Mean popularity by danceability quartile and genre" src="assets/quartiles.html" height="560" loading="lazy"></iframe>

Each line groups tracks into four danceability quartiles **within that
genre**. Hip-hop's mean popularity falls from about 52.8 in its lowest
quartile to 27.3 in its highest; this is a descriptive association.

### Grouped summary

| Genre | Tracks | Mean danceability | Mean popularity | Correlation |
|:---|---:|---:|---:|---:|
| classical | 933 | 0.382 | 13.52 | 0.212 |
| electronic | 1,000 | 0.653 | 44.33 | 0.034 |
| hip-hop | 990 | 0.736 | 38.05 | -0.276 |
| pop | 888 | 0.620 | 45.19 | -0.041 |
| rock | 988 | 0.543 | 18.45 | 0.064 |

The correlations summarize direction and linear strength within each label.
They range from positive for classical to negative for hip-hop; near-zero
values do not rule out nonlinear relationships.

## Assessment of Missingness

Among the 4,799 selected tracks, tempo is missing for **1,002** and the
matched artist follower count for **300**. For each field, we performed
permutation tests comparing the mean of another variable between rows where
that field is missing and rows where it is observed. The statistic is the
absolute difference in means; the significance level is 0.05. These
comparisons were selected after initial exploration.

| Missing field | Compared field | Absolute mean difference | Permutation p-value |
|:---|:---|---:|---:|
| Tempo | Energy | 0.142 | 0 of 2,000 |
| Tempo | Duration in milliseconds | 2,182 | 0.604 |
| Artist followers | Energy | 0.044 | 0.0055 |
| Artist followers | Duration in milliseconds | 4,610 | 0.4965 |

Both missingness indicators show evidence of an association with energy in
this sample. We did not detect a difference in mean duration for either
field; a non-significant result does **not** prove independence. For tempo
and energy, none of the 2,000 shuffled differences was as extreme as the
observed difference; this does not mean the true p-value is literally zero.

<iframe title="Energy when tempo is missing or observed" src="assets/missing-tempo.html" height="560" loading="lazy"></iframe>

Mean energy is approximately 0.462 when tempo is missing and 0.604 when it
is observed. Our tentative working explanation is **MAR**: measured audio
features may help explain whether tempo is recorded. Tempo could also be
**NMAR** if its own unobserved value affects whether it can be detected.
Information about the audio extraction process and recording conditions
could help explain that mechanism.

Our tentative working explanation for the joined follower field is MAR if
observed artist or genre characteristics affect matching; it could be NMAR
if an artist's unobserved follower count
affects whether that artist appears in the source. Name ambiguity and the
matching process also contribute to its missingness. These tests cannot
distinguish MAR from NMAR on their own.

The complete original tracks file has one missing artist name, album name,
and track name, all on the same track outside our selected genres. Separate
permutation tests against danceability yielded p = 0.709 for each. We
tentatively consider MCAR for these three fields if a shared collection
error caused the omissions, but one missing row cannot establish the
mechanism.

The original artist file has three missing names and eleven missing
follower counts. Tests against artist-level popularity yielded p = 0.6805
and p = 0.733, respectively. We tentatively consider MCAR for each field if
collection omissions occurred independently of artist characteristics.
Other observed or unobserved characteristics may be relevant; the small
numbers of missing records prevent a confident classification. A
non-significant test alone does not establish MCAR.

## Hypothesis Testing

**Null hypothesis:** Within each genre, danceability and popularity are
independent, so popularity values are exchangeable among tracks in that
genre.

**Alternative hypothesis:** Tracks above their genre's median danceability
have higher average popularity across the five genres.

Within each genre, we split tracks into those above the median danceability
and those at or below it. For each genre, we subtracted the lower group's
mean popularity from the higher group's mean. Our test statistic is the
average of these five differences, giving each genre equal weight.

We shuffled popularity scores **within** genres 3,000 times and compared
the simulated differences with the observed difference. We chose a
one-sided test because the question asks whether popularity is higher, and
used a 5% significance level.

The observed average difference was **-1.62 popularity points**, with a
one-sided permutation **p-value of 0.975**. We fail to reject the null in
favor of a positive average difference. This does not establish that there
is no relationship in every genre: the individual differences vary, and an
average can mask opposing patterns.

<iframe title="Permutation distribution for the average within-genre difference" src="assets/hypothesis-test.html" height="500" loading="lazy"></iframe>

The result is observational. Tracks by the same artist may not be
independent, and the findings do not show that changing danceability causes
a change in popularity.

## Framing a Prediction Problem

We use **regression** to predict the continuous popularity score for a
track at a data snapshot. We assume the genre label, duration, explicit
flag, and audio features are known at that moment while the score is
withheld. This is a reconstruction of a contemporaneous score, not a
forecast of future success.

We evaluate using **root mean squared error (RMSE)** in popularity points.
It penalizes larger errors more than mean absolute error, making large
mistakes especially visible. The same genre-stratified holdout was used for
both models: 3,599 tracks for training and 1,200 for testing. Repeated
track IDs were removed before splitting, though songs by the same artist
may appear in both sets.

## Baseline Model

The baseline is linear regression in a scikit-learn pipeline. Its two
original features are **danceability** (one quantitative feature) and
**genre** (one nominal feature, one-hot encoded). There are no ordinal
features. Its held-out RMSE is **27.87 popularity points**.

An error of that size is substantial on a 0–100 scale, so the baseline is a
useful starting reference but leaves room for a more informative model.

## Final Model

The final pipeline uses linear regression and includes danceability, energy,
acousticness, valence, instrumentalness, duration, the explicit flag, and
genre. We also engineered **danceability × energy** and **danceability ×
acousticness**: these represent combinations of rhythmic suitability with
intensity and acoustic character. An energetic, danceable track might fit a
different listening context than a danceable but quiet track; acousticness
might also change how danceability relates to audience preferences. These
are reasons to test the features, not claims that they cause popularity.

The original features have the following motivations at the chosen
prediction time:

| Features | Why consider them? |
|:---|:---|
| Genre | Different musical audiences may have different popularity patterns. |
| Danceability and energy | Rhythm and intensity can describe the listening context. |
| Acousticness and instrumentalness | Production style and the presence of vocals may relate to audience preferences. |
| Valence | A track's musical mood may relate to listening preferences. |
| Duration | Track length can affect the contexts in which people listen. |
| Explicit flag | Content restrictions may change which audiences hear a track. |

We standardized the quantitative features and compared polynomial degrees
1 and 2 using three-fold cross-validation on the training set. Degree **2**
performed best. The final model was refit on all training data and achieved
**27.27 RMSE** on the same holdout, an improvement of **0.60 points** from
the baseline. This comparison supports an improvement for this split and
sample; it does not guarantee the same gain for future tracks.

## Fairness Analysis

We compared the fixed final model's test errors for **pop** and **classical**
tracks. The null hypothesis is that the paired errors are exchangeable
between these groups; the alternative is that their RMSEs differ. We used
the absolute difference in RMSE as the statistic, a 5% significance level,
and 3,000 permutations of group labels while keeping predictions paired
with their true values.

Pop tracks had RMSE **32.96** (222 tracks), and classical tracks had RMSE
**18.82** (233 tracks). The observed absolute difference was **14.14
points**. None of the 3,000 permutations was as extreme as the observed
difference; the simulated p-value is 0 out of 3,000, which does not mean
the true p-value is literally zero. Under the exchangeability
assumption, we reject the null and find evidence that error differs between
these two groups in this test set.

Genre is a musical label rather than a demographic identity, and this one
comparison does not establish broader social fairness. Differences in
genre composition and score distributions can also affect the comparison.
The groups were chosen for an exploratory comparison after inspecting
group errors, so the reported p-value does not account for that selection.
