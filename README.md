# Can We Predict the Winner of a Professional League of Legends Match at 20 Minutes?

**Author:** Leadon Liao  
**Course:** DSC 80, University of California San Diego  
**Dataset:** Oracle's Elixir 2025 League of Legends Esports Match Data

## Introduction

League of Legends is a competitive team-based game in which two teams of five players compete to destroy the opposing team's base. Each player has a specific role, and teams must work together using different strategies to gain an advantage.

In this project, we investigate the following question: How accurately can we predict the winner of a professional League of Legends match using statistics available at the 20-minute mark? This question is interesting because it helps us understand how much information about the final outcome is already reflected in a team's early-game performance. It may also reveal which gameplay statistics are most useful for predicting success.

Our dataset comes from Oracle's Elixir and contains professional League of Legends match data from 2025. The original dataset contains 120,528 rows and 165 columns, covering six position categories: Top, Jungle, Middle, Bot, Support, and Team. Each category contains 20,088 observations.

Several columns are particularly relevant to our analysis:
- gameid: Identifies the match associated with each observation.
- position: Identifies the player's position or whether the observation represents team-level statistics.
- result: Indicates whether a team won (1) or lost (0).
- side: Identifies whether a team played on the Blue or Red side.
- kills, deaths, and assists: Measure a player's combat performance.
- damagetochampions: Measures the damage dealt to opposing champions.
- earnedgold: Measures the amount of gold earned.
- damageshare and goldshare: Represent a player's share of their team's total damage and gold.
- visionscore: Measures a player's contribution to vision control.
- golddiffat20, xpdiffat20, and csdiffat20: Measure the team's gold, experience, and creep score advantages or disadvantages at 20 minutes.
- killsat20, assistsat20, and deathsat20: Record the team's combat statistics at the 20-minute mark.

We first explore differences between Bot (also known as ADC) and Jungle players to better understand their contributions to team performance. We then use team-level statistics to build machine learning models that predict match outcomes.

## Data Cleaning and Exploratory Data Analysis

Our dataset comes from Oracle's Elixir and contains professional League of Legends match data from 2025. The original dataset contains 120,528 rows and 165 columns, with observations for six position categories: Top, Jungle, Middle, Bot, Support, and Team.

### Data Cleaning

We first loaded the dataset using `pd.read_csv()` with `low_memory=False` to properly handle the large dataset. We then checked the number of observations in each position category. Each category contained 20,088 observations.

For our exploratory analysis, we focused on Bot (ADC) and Jungle players. We filtered the original DataFrame to keep only rows where `position` was either `bot` or `jng`:

```python
cleaned_df = df[df['position'].isin(['bot', 'jng'])].copy()
```

This produced a DataFrame with 40,176 rows and 165 columns. We examined missing values in the variables relevant to our analysis, including `result`, `kills`, `deaths`, `assists`, `damagetochampions`, `earnedgold`, `damageshare`, `earnedgoldshare`, and `visionscore`. These variables contained no missing values after filtering, so we did not need to remove any observations due to missingness in these columns.

Some other columns, particularly team-level statistics, were entirely missing in this player-level subset. Since these columns were not relevant to our Bot-versus-Jungle comparison, we did not use them in our exploratory analysis.

The following table shows the first five rows of our cleaned DataFrame:

| gameid | position | result | kills | deaths | assists | damage to champions | earned gold | vision score |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| LOLTMNT03_179647 | jng | 0 | 0 | 3 | 1 | 4,963 | 3,906 | 29 |
| LOLTMNT03_179647 | bot | 0 | 1 | 3 | 1 | 6,898 | 5,884 | 10 |
| LOLTMNT03_179647 | jng | 1 | 1 | 0 | 10 | 4,924 | 7,217 | 34 |
| LOLTMNT03_179647 | bot | 1 | 8 | 0 | 3 | 14,474 | 10,109 | 21 |
| LOLTMNT06_96134 | jng | 1 | 3 | 0 | 17 | 11,818 | 8,069 | 46 |

### Univariate Analysis

We examined the distributions of damage dealt to champions and gold earned by Bot and Jungle players.

**Damage Distribution:** The histogram shows that Bot players generally deal more damage to champions than Jungle players. This is reflected in the higher average damage dealt by Bot players.

<iframe
  src="assets/damage-distribution.html"
  width="100%"
  height="600"
  frameborder="0"
></iframe>

**Gold Distribution:** The gold distribution also shows that Bot players generally earn more gold than Jungle players. This is consistent with their higher average damage and their role in dealing damage during team fights.

<iframe
  src="assets/gold-distribution.html"
  width="100%"
  height="600"
  frameborder="0"
></iframe>

### Bivariate Analysis

We also examined the relationship between player statistics and match outcomes.

**Damage by Position and Match Outcome:** The box plot shows that winning players generally deal more damage than losing players for both Bot and Jungle positions. This suggests that higher damage output is associated with winning matches, although damage alone does not determine the outcome.

<iframe
  src="assets/damage-by-outcome.html"
  width="100%"
  height="600"
  frameborder="0"
></iframe>

**Gold Earned vs. Damage Dealt:** The scatter plot shows a positive relationship between gold earned and damage dealt. Players who earn more gold generally deal more damage, and Bot players tend to occupy higher ranges of both statistics than Jungle players.

<iframe
  src="assets/gold-vs-damage.html"
  width="100%"
  height="600"
  frameborder="0"
></iframe>

### Interesting Aggregates

We created a pivot table to compare average player statistics across positions and match outcomes. The table below shows the average assists, damage share, gold share, kills, and vision score for winning and losing Bot and Jungle players.

| Position | Result | Average assists | Damage share | Gold share | Average kills | Vision score |
|---|---|---:|---:|---:|---:|---:|
| Bot | Loss | 3.92 | 26.61% | 25.85% | 3.03 | 30.68 |
| Bot | Win | 8.28 | 27.39% | 25.58% | 6.84 | 34.22 |
| Jungle | Loss | 5.15 | 16.30% | 19.43% | 2.27 | 42.13 |
| Jungle | Win | 11.04 | 17.08% | 19.88% | 4.58 | 46.34 |

The table shows that winning players generally have more kills and assists than losing players in both positions. Bot players have a higher average damage share and gold share, while Jungle players have higher vision scores. These differences reflect the different responsibilities of the two roles and help explain how each contributes to team performance.

## Assessment of Missingness

### NMAR Analysis

One column that could potentially be Not Missing At Random (NMAR) is `goldat25`, which records a player's gold at the 25-minute mark. One possible explanation is that the likelihood of recording this value could depend on the actual gold amount. For example, unusually low gold values might be less likely to be recorded. If the probability of a value being missing depends on the unobserved gold amount itself, this would be an NMAR mechanism.

However, we cannot establish that `goldat25` is NMAR using the dataset alone. Its missingness could instead be related to how match information was collected and recorded. Additional information about the data collection process, such as whether certain gold values or match statistics were more likely to be omitted, could help explain the missingness and potentially make it MAR.

### Missingness Dependency

We investigated whether the missingness of `firstbloodassist` was associated with other variables in the dataset. We focused on Blue-side Bot observations, giving us 10,044 observations. Of these, 820 values were missing, representing approximately **8.16%**.

We used permutation tests with Total Variation Distance (TVD) to examine whether missingness was associated with `datacompleteness` and `result`. We used a significance level of 0.05 and 1,000 permutations.

**Relationship with Data Completeness**

First, we tested whether the missingness of `firstbloodassist` was associated with `datacompleteness`.

- **Null Hypothesis:** The missingness of `firstbloodassist` is independent of `datacompleteness`.
- **Alternative Hypothesis:** The missingness of `firstbloodassist` is associated with `datacompleteness`.

The observed TVD was **1.00**, with a p-value of **0.000999**. Since the p-value is below 0.05, we reject the null hypothesis. We found a strong association: `firstbloodassist` was never missing in complete records, but it was always missing in partial records.

This suggests that the missingness of `firstbloodassist` is strongly related to the completeness of the match data.

**Relationship with Match Result**

Next, we tested whether the missingness of `firstbloodassist` was associated with `result`, which indicates whether a team won or lost.

- **Null Hypothesis:** The missingness of `firstbloodassist` is independent of match result.
- **Alternative Hypothesis:** The missingness of `firstbloodassist` is associated with match result.

The observed TVD was approximately **0.00125**, with a p-value of **0.971**. Since the p-value is much greater than 0.05, we fail to reject the null hypothesis. We did not find sufficient evidence that missingness in `firstbloodassist` is associated with whether a team won or lost.

Overall, our analysis suggests that missingness in `firstbloodassist` is strongly associated with data completeness, but not with match result. This indicates that incomplete match records, rather than whether a team won or lost, are related to the missing values.
<iframe
  src="assets/missingness-permutation.html"
  width="100%"
  height="600"
  frameborder="0"
></iframe>

## Hypothesis Testing

We investigated whether Bot and Jungle players differ in how their damage contributions are associated with winning matches. We used `damageshare` as our comparison metric, which measures the proportion of a team's total damage dealt by a player.

We chose damage share instead of raw damage because Bot and Jungle players have different responsibilities and typically deal different amounts of damage. Using damage share allows us to compare their contributions relative to their own teams rather than simply comparing total damage.

Our hypotheses were:

- **Null Hypothesis:** The difference in damage-share advantage between winning and losing teams is approximately the same for Bot and Jungle players.
- **Alternative Hypothesis:** The difference in damage-share advantage between winning and losing teams differs between Bot and Jungle players.

We used a permutation test to evaluate these hypotheses. Our test statistic compared the difference in average damage share between winning and losing players for Bot with the corresponding difference for Jungle. In other words, we measured how much the winning-versus-losing damage-share difference varied between the two positions.

We chose this statistic because it directly measures the difference we wanted to investigate. We used a significance level of **0.05**, meaning we would reject the null hypothesis if the observed result was sufficiently unlikely under the assumption that the null hypothesis was true.

The observed test statistic was approximately **-0.0000245**, with a p-value of approximately **0.9857**.

Since the p-value is much larger than 0.05, we fail to reject the null hypothesis. We do not find sufficient statistical evidence that Bot and Jungle players differ in their winning-versus-losing damage-share advantage.

This does not prove that the two roles contribute identically to team success. Rather, our analysis did not identify a statistically significant difference using this particular metric.

## Framing a Prediction Problem

We framed our prediction task as a binary classification problem.

Our goal is to predict whether a professional League of Legends team will eventually win or lose using information available at the 20-minute mark.

The target variable is `result`, where 1 represents a win and 0 represents a loss. We chose this variable because the main goal of our project is to predict the final outcome of a match.

We selected team-level statistics available at 20 minutes, including gold, experience, creep score, their corresponding differences against the opposing team, and kills, assists, and deaths.

To prevent data leakage, we excluded statistics that would only become available after the 20-minute prediction point or after the match had ended.

We split the dataset into training and testing sets using match IDs as groups. This ensures that the two teams from the same match cannot appear in both sets, preventing information from the same match from leaking between the two sets.

We used accuracy as our primary evaluation metric because it measures the proportion of predictions that correctly identify the match outcome. Since our task is a binary classification problem with win and loss as the two possible outcomes, accuracy provides a straightforward way to evaluate how often our model makes correct predictions. We also report precision, recall, and F1-score to provide a more complete evaluation of model performance.

## Baseline Model

Our baseline model is a Support Vector Machine (SVM) classifier with an RBF kernel. We chose this model as a starting point to evaluate how well 20-minute gameplay statistics can predict the final match outcome.

We used six quantitative features available at the 20-minute mark:

- `golddiffat20`: Gold difference between the two teams.
- `xpdiffat20`: Experience difference between the two teams.
- `csdiffat20`: Creep score difference between the two teams.
- `killsat20`: Number of kills.
- `assistsat20`: Number of assists.
- `deathsat20`: Number of deaths.

All six features are quantitative. We used **6 quantitative features, 0 ordinal features, and 0 nominal features**. Since all features were numerical, no categorical encoding was necessary. We standardized the features using `StandardScaler` within a scikit-learn Pipeline before training the SVM.

We used an 80/20 grouped train/test split based on game IDs to prevent the two teams from the same match from appearing in both sets. We also used grouped five-fold cross-validation to tune the SVM's hyperparameters.

The baseline model achieved the following results on the held-out test set:

- **Accuracy:** 79.87%
- **Precision:** 80.00%
- **Recall:** 79.65%
- **F1-score:** 79.83%

We believe this is a reasonably strong baseline because the model correctly predicts approximately 80% of match outcomes using only six features. This is substantially better than a simple 50% guessing baseline for a balanced win/loss classification task. However, there is still room for improvement, which motivates our final model.

## Final Model

For our final model, we used an SVM classifier with an RBF kernel, building on the baseline model. We kept the six original features and added three opponent-related features: `opp_killsat20`, `opp_assistsat20`, and `opp_deathsat20`.

We also created three new features:

- `team_kda_at20`: The team's kills and assists divided by its deaths.
- `opp_kda_at20`: The opponent's kills and assists divided by its deaths.
- `kda_advantage_at20`: The difference between the team's KDA and the opponent's KDA.

We chose these features because kills, assists, and deaths reflect how teams perform during fights. A team that participates in more kills while avoiding deaths may have an advantage over its opponent. Comparing the two teams' KDA values helps represent this advantage more directly than looking at either team's statistics alone. When calculating KDA, we used a minimum denominator of 1 to avoid division by zero.

This gave us 12 quantitative features, with no ordinal or nominal features. We implemented feature engineering, standardization, and model training within a single scikit-learn Pipeline. We used `StandardScaler` to standardize the numerical features before applying the SVM.

To select the best hyperparameters, we used `GridSearchCV` with five-fold cross-validation. We tested different values of `C` (0.1, 1, 10, and 100) and `gamma` (0.0001, 0.001, 0.01, and 0.1). These parameters control the model's regularization and the influence of individual training observations.

The best hyperparameters were:

- `C = 100`
- `gamma = 0.001`

The final model achieved the following results on the held-out test set:

- **Accuracy:** 80.11%
- **Precision:** 80.10%
- **Recall:** 80.14%
- **F1-score:** 80.12%

Compared with our baseline model's accuracy of 79.87%, the final model improved accuracy by approximately 0.24 percentage points. Although the improvement is modest, the added opponent statistics and KDA-based features provide another way to represent each team's combat performance relative to its opponent.

One limitation is that the final model used regular five-fold cross-validation for hyperparameter tuning, while the baseline used grouped five-fold cross-validation. This means teams from the same match could appear in different folds during final-model tuning. However, both models were evaluated using a held-out test set split by game ID.

## Fairness Analysis

We investigated whether our final model performs differently for Blue-side and Red-side teams.

We selected precision as our evaluation metric. Precision measures the proportion of teams predicted to win that actually won. We chose this metric to compare how reliable the model's win predictions are for each side.

Our groups were Blue-side teams and Red-side teams. Our hypotheses were:

- **Null Hypothesis:** The model has approximately equal precision for Blue-side and Red-side teams, and any observed difference is due to random chance.
- **Alternative Hypothesis:** The model has lower precision for Blue-side teams than for Red-side teams.

The observed precision was:

- **Blue-side precision:** 80.82%
- **Red-side precision:** 79.25%

Our test statistic was the difference in precision:

**Test Statistic = Blue-side Precision - Red-side Precision**

The observed difference was approximately **1.58 percentage points**.

We performed a one-sided permutation test with 10,000 repetitions by randomly shuffling the Blue-side and Red-side labels while keeping the model predictions and actual outcomes fixed. We used a significance level of 0.05.

The resulting p-value was approximately **0.8068**. Since this value is greater than 0.05, we fail to reject the null hypothesis.

Therefore, we do not find statistically significant evidence that our model has lower precision for Blue-side teams than for Red-side teams. Although the observed precision was higher for Blue-side teams, this difference could plausibly be due to random variation.

This analysis does not prove that the model is perfectly fair. It only indicates that we did not find sufficient evidence of the particular performance disparity tested.
