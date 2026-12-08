# ReelFactor: A Hybrid MovieLens Recommendation Engine

**Author:** Sharjeel  
**Project type:** Machine-learning application and technical report  
**Dataset:** MovieLens `ml-latest-small`  
**Interface:** Streamlit

## Abstract

ReelFactor is an interactive movie recommender built around collaborative filtering. The application converts MovieLens ratings into a user–movie matrix, learns a 20-dimensional latent representation with truncated singular value decomposition (SVD), and derives movie-to-movie similarity from the learned movie factors. A Streamlit interface exposes four ways to generate suggestions: similar-title lookup, personalization from a highly rated title, direct SVD ranking, and a simple hybrid score. It also provides a small preference-analysis view and records relevance feedback during the current browser session.

The supplied snapshot contains 100,836 ratings from 610 users. Only 1.70% of the user–movie matrix is observed, so the central challenge is ranking plausible titles from very sparse evidence. An independent per-user holdout check found that the SVD ranking placed at least one held-out, highly rated movie in the top ten for 74.24% of eligible users. At the same time, the reconstructed values were poorly calibrated as literal star ratings. ReelFactor should therefore be understood as a ranking prototype rather than a dependable rating predictor.

## 1. Project objectives

The project was designed to demonstrate how several recommender-system ideas can be combined in one usable application:

1. Represent explicit movie ratings as a sparse user–item matrix.
2. Learn compact user and movie representations through matrix factorization.
3. Find related movies by comparing their latent vectors.
4. Produce personalized rankings while excluding titles a user has already rated.
5. Compare a direct model ranking with a hybrid ranking.
6. Present recommendations, rating behaviour, history, and feedback in a single dashboard.

The implementation is intentionally compact. Its value is educational: the complete path from CSV files to an interactive recommendation can be inspected in one Python script.

## 2. Dataset

The project uses the September 2018 MovieLens small snapshot distributed by GroupLens. The archive contains four tables:

| File | Rows | Main fields | Role in ReelFactor |
|---|---:|---|---|
| `ratings.csv` | 100,836 | `userId`, `movieId`, `rating`, `timestamp` | Trains the recommender |
| `movies.csv` | 9,742 | `movieId`, `title`, `genres` | Supplies display titles; genres are not modelled |
| `links.csv` | 9,742 | `movieId`, `imdbId`, `tmdbId` | Loaded, but not used for recommendations |
| `tags.csv` | 3,683 | `userId`, `movieId`, `tag`, `timestamp` | Loaded, but not used for recommendations |

There are 610 distinct users and 9,724 movies with at least one rating. Eighteen catalogue entries have no rating in this snapshot and therefore cannot appear in the learned matrix. Ratings use half-star steps from 0.5 to 5.0. Their mean is 3.502 and their median is 3.5, showing that the recorded opinions lean positive.

![Distribution of MovieLens ratings](assets/rating_distribution.png)

Activity is uneven. A typical user, measured by the median, rated 70.5 movies, while the median rated movie received only three ratings. This long-tail pattern matters because popular titles provide much more evidence than obscure titles. A model can consequently learn reliable patterns for well-known films while remaining uncertain about rarely rated ones.

After pivoting the ratings, the matrix has 610 rows and 9,724 movie columns. Its density is approximately 1.70%; equivalently, 98.30% of possible user–movie pairs are missing. Those missing cells do not mean that a user dislikes a movie. In most cases, the person simply has not watched or scored it.

## 3. System design

```mermaid
flowchart LR
    A[MovieLens CSV files] --> B[Load and cache data]
    B --> C[User-movie rating matrix]
    C --> D[Replace missing cells with zero]
    D --> E[Truncated SVD: 20 factors]
    E --> F[Reconstructed user scores]
    E --> G[Movie latent vectors]
    G --> H[Cosine similarity]
    F --> I[SVD recommendations]
    H --> J[Similar and personalized recommendations]
    I --> K[Hybrid ranking]
    J --> K
    I --> L[Streamlit dashboard]
    J --> L
    K --> L
```

The application loads the CSV files through a cached Streamlit function. It then builds the rating matrix with users as rows and movies as columns. Missing entries are replaced by zero before factorization. This is simple and makes the matrix suitable for the selected implementation, but it is also the project's most important modelling compromise: an unknown preference is temporarily encoded as though it were an extremely negative observation.

## 4. Recommendation methods

### 4.1 Latent-factor model

Truncated SVD approximates the filled rating matrix \(R\) with a lower-rank product:

\[
R \approx U\Sigma V^{T}.
\]

The implementation keeps 20 components and fixes `random_state=42`. Multiplying the transformed user matrix by the movie components reconstructs a score for every user–movie pair already represented in the matrix. For a selected user, titles present in the original rating history are removed and the remaining scores are sorted from largest to smallest.

The 20 retained components account for 39.21% of the variance measure reported for the full filled matrix. That number describes compression of the zero-filled table; it should not be read as 39.21% recommendation accuracy.

### 4.2 Similar movies

Each movie also receives a 20-number vector from the SVD components. ReelFactor compares two movie vectors \(a\) and \(b\) with cosine similarity:

\[
\operatorname{sim}(a,b)=\frac{a\cdot b}{\lVert a\rVert\lVert b\rVert}.
\]

A value near 1 means that the latent vectors point in a similar direction. It does not guarantee similar genre, plot, cast, or quality. Because the vectors come only from rating behaviour, the method is collaborative rather than content-based, even though the result is presented as a list of similar titles.

### 4.3 Personalized suggestions

For personalization, the program selects one of the user's highest-rated movies. If several titles share the maximum score, the first title after sorting becomes the seed. It retrieves neighbours of that seed, removes movies the user has already rated, and returns the requested number of results.

This approach is easy to explain, but it reduces a person's taste to one seed title. A user who loves both crime dramas and animated family films will receive suggestions influenced mainly by whichever highly rated title happens to be selected.

### 4.4 Hybrid score

The hybrid mode takes up to 20 candidates from the SVD ranking and up to 20 neighbours of the user's seed movie. Candidates appearing in only one list receive zero for the missing component. The final value is the arithmetic mean of the SVD score and cosine similarity.

This is a useful demonstration of score fusion, but the two inputs are not on comparable scales. Cosine similarity is bounded, whereas reconstructed SVD values in the full model range from about −4.18 to 9.45. The SVD component can therefore dominate the average. Normalizing each score, converting both lists to ranks, or learning fusion weights from validation data would produce a more defensible hybrid.

## 5. Application interface

The Streamlit dashboard contains three tabs.

### Recommendation dashboard

The user chooses one of four modes and requests between one and ten suggestions. Similar-title mode accepts a movie ID. The other modes accept a user ID. Results appear in a table, and the five most recent actions are retained in session history.

### User preference analysis

For a selected user, the application reports how many movies were rated, the average score, five highly rated titles, and a chart of rating frequencies. This view helps explain the evidence behind a personalized result, although it does not expose genre-level preferences.

### Feedback collection

The feedback tab records whether a recommendation was relevant or irrelevant. Entries remain in Streamlit session state and are displayed during that session. They are not written to a database and do not currently retrain the model or alter its weights. The feature is therefore a feedback-collection prototype, not yet a closed learning loop.

## 6. Example outputs

The following examples were reproduced from the supplied data and the same core calculations used by `task.py`.

### Similar to *Toy Story* (movie ID 1)

| Rank | Movie | Similarity |
|---:|---|---:|
| 1 | *Willy Wonka & the Chocolate Factory* (1971) | 0.7707 |
| 2 | *Roommates* (1995) | 0.7007 |
| 3 | *Father of the Bride Part II* (1995) | 0.6600 |
| 4 | *Venom* (1982) | 0.6582 |
| 5 | *Toy Story 2* (1999) | 0.6566 |

The presence of *Toy Story 2* is intuitive, but several other neighbours are not obvious content matches. This illustrates why latent similarity should be interpreted as a pattern in audience behaviour, not as a statement that two films share the same story or genre.

### SVD ranking for user 1

| Rank | Movie | Reconstructed score |
|---:|---|---:|
| 1 | *Terminator 2: Judgment Day* (1991) | 3.7035 |
| 2 | *Aliens* (1986) | 3.5728 |
| 3 | *The Sixth Sense* (1999) | 3.3523 |
| 4 | *The Breakfast Club* (1985) | 3.1700 |
| 5 | *Stand by Me* (1986) | 3.1111 |

These values are useful for ordering candidates. They should not be presented as precise forecasts of the stars user 1 would assign.

### Personalized ranking for user 1

The selected seed was *Seven* (1995), one of the user's highest-rated titles. After already-rated movies were removed, the leading suggestions were *The Shawshank Redemption*, *Léon: The Professional*, and *Natural Born Killers*. Those results are more visibly aligned with a crime-thriller seed than the general SVD list.

For the same user, the hybrid top five matched the SVD top five. The similarity candidates did not contribute enough, after the unnormalized averaging rule, to change the leading positions. This is evidence that the current hybrid is structurally present but not yet balanced.

## 7. Independent evaluation

The original application does not include a train–test evaluation. To check whether its ranking signal generalizes, I reproduced the SVD procedure under a deterministic holdout protocol:

- For every user, 80% of ratings were assigned to training and 20% to testing.
- The split used random seed 42.
- Training contained 80,672 ratings; testing contained 20,164.
- A held-out movie counted as relevant when its actual rating was at least 4.0.
- Movies rated in training were excluded from each user's candidate list.
- Ranking quality was measured with Precision@10, Recall@10, and Hit Rate@10.

| Ranking measure | Result |
|---|---:|
| Eligible users | 594 |
| Precision@10 | 0.2057 |
| Recall@10 | 0.1878 |
| Hit Rate@10 | 0.7424 |

In practical terms, an average top-ten list contained about 2.06 relevant held-out movies, and 74.24% of eligible users received at least one such movie. This suggests that the latent factors capture useful preference structure despite the extreme sparsity.

The rating-error results tell a different story:

| Predictor | RMSE | MAE |
|---|---:|---:|
| SVD reconstruction, clipped to 0.5–5.0 | 2.8142 | 2.5982 |
| Global mean | 1.0372 | 0.8217 |
| Movie mean | 0.9790 | 0.7552 |
| User mean | 0.9326 | 0.7254 |

![Holdout RMSE comparison](assets/holdout_rmse.png)

The SVD values perform far worse than simple averages when treated as star predictions. The main reason is the treatment of missing data. Replacing unknown entries with zero pulls the reconstruction toward an artificial value far below the rating scale. The absence of user and movie bias terms adds another limitation. The model can still rank some relevant titles near the top, but its numeric output is not calibrated.

This distinction is important for honest reporting. A recommender may be useful for ranking even when its scores are not meaningful ratings. The interface would be clearer if `predicted_rating` were renamed `ranking_score` until a properly regularized rating model is introduced.

## 8. Limitations

### Missing ratings are not negative ratings

Zero filling is the largest weakness. It confuses “not observed” with a score below the minimum possible rating. A model trained only on observed entries, such as regularized matrix factorization or alternating least squares with confidence weights, would represent the problem more faithfully.

### Scores are uncalibrated

The full reconstruction ranges well outside the 0.5–5.0 scale. Clipping improves the error only slightly and does not repair the underlying objective. Displayed scores should be described as ranking signals.

### Hybrid fusion is unbalanced

Averaging an unbounded reconstruction score with cosine similarity gives the former excessive influence. Rank fusion or validation-based normalization should be tested before calling the hybrid an improvement.

### Feedback does not yet change the model

Feedback disappears when the session ends. It is not persisted, aggregated, or used to update user factors. A production version would need storage, identity handling, abuse controls, and a retraining or online-update policy.

### Cold start remains unresolved

A new user has no row in the matrix, and a new or unrated movie has no learned vector. The current interface works only for IDs already represented in the snapshot. Genre, tag, popularity, or onboarding preferences could provide a fallback.

### Metadata is underused

Genres, tags, and external identifiers are available but do not affect recommendations. Adding a content profile would help explain suggestions and support cold-start cases. It would also make the system a more genuine hybrid of collaborative and content signals.

### Memory use is high for the catalogue size

The dense movie-similarity matrix contains 9,724 × 9,724 values. Stored as 32-bit floats, it occupies about 360.7 MiB before DataFrame overhead. Keeping only the nearest neighbours for each movie, or computing similarity on demand, would scale more gracefully.

### The snapshot is old and development-oriented

The ratings end in September 2018. Preferences, catalogue coverage, and movie popularity have changed since then. GroupLens also describes `ml-latest-small` as a development dataset rather than a stable benchmark release, so exact results should be tied to this snapshot.

## 9. Recommended improvements

The most valuable next version would make five changes:

1. **Train on observed ratings only.** Add global, user, and movie bias terms with regularization, then tune the number of latent factors on validation data.
2. **Evaluate every mode.** Compare popularity, item similarity, SVD, and hybrid rankings with Precision@K, Recall@K, NDCG@K, catalogue coverage, and diversity.
3. **Normalize hybrid inputs.** Test rank-based fusion and learned weights instead of averaging incompatible raw scores.
4. **Use metadata for cold start.** Build genre and tag profiles for new users and unrated movies.
5. **Persist feedback safely.** Store consented feedback in a database and define how it changes future rankings.

Additional interface improvements would include searching by movie title instead of requiring an ID, showing genres beside each result, explaining why a title was suggested, and allowing a new visitor to rate a small set of familiar films.

## 10. Running the project

Install the dependencies:

```bash
pip install -r requirements.txt
```

Keep the four CSV files in the repository root, beside `task.py`, and start Streamlit:

```bash
streamlit run task.py
```

The evaluation used for this report can be reproduced with:

```bash
python scripts/evaluate.py
```

It writes the numerical results to `analysis_results.json`.

## 11. Repository structure

```text
reelfactor-movielens-recommender/
├── README.md
├── DATA_NOTICE.md
├── ORIGINALITY_CHECK.md
├── analysis_results.json
├── links.csv
├── movies.csv
├── ratings.csv
├── requirements.txt
├── tags.csv
├── task.py
├── assets/
│   ├── holdout_rmse.png
│   └── rating_distribution.png
└── scripts/
    └── evaluate.py
```

## 12. Conclusion

ReelFactor demonstrates a complete educational recommender: sparse ratings are factorized into latent representations, those representations support both user rankings and movie-neighbour lookup, and the results are exposed through an interactive dashboard. The holdout ranking results show that the approach finds relevant movies for many users. The rating-error results also expose a clear modelling flaw caused by treating missing preferences as zeros.

The project is therefore best presented as a transparent prototype with measurable strengths and known limitations. Its next step is not a larger interface, but a better objective: learn from observed ratings, calibrate or rename the scores, balance the hybrid, and evaluate all recommendation modes under the same protocol.

## References

1. F. Maxwell Harper and Joseph A. Konstan. 2015. “The MovieLens Datasets: History and Context.” *ACM Transactions on Interactive Intelligent Systems* 5(4), Article 19. https://doi.org/10.1145/2827872
2. GroupLens Research. “MovieLens Latest Small Dataset README.” https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html
3. Fabian Pedregosa et al. 2011. “Scikit-learn: Machine Learning in Python.” *Journal of Machine Learning Research* 12, 2825–2830.
4. Streamlit. “Caching and State.” https://docs.streamlit.io/develop/api-reference/caching-and-state

## Dataset acknowledgement

MovieLens data were provided by GroupLens Research at the University of Minnesota. This is a non-commercial educational project. No endorsement by GroupLens or the University of Minnesota is implied. See `DATA_NOTICE.md` for the redistribution conditions that accompany the included files.
