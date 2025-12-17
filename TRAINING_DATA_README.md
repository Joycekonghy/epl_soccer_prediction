# Training Data Documentation

## Dataset Overview

**File**: `data/teamStrength/merged_complete_dataset.csv`

**Total Matches**: 3,930  
**Total Columns**: 66  
**Date Range**: August 16, 2014 - November 30, 2025  
**EPL Seasons Covered**: 11 seasons (2014/15 through 2025/26)

---

## Data Quality Status

### READY FOR TRAINING

The dataset has been thoroughly cleaned and validated:

- **No duplicate matches**
- **No duplicate columns**
- **No unnamed columns**
- **No infinite values**
- **No high multicollinearity** (>0.95 correlation)
- **2020/2021 season properly excluded** (COVID-affected season)

---

## EPL Seasons Coverage

| Season | Matches | Date Range | Status |
|--------|---------|------------|--------|
| 2014/2015 | 380 | Aug 16, 2014 - May 24, 2015 | Complete |
| 2015/2016 | 380 | Aug 8, 2015 - May 17, 2016 | Complete |
| 2016/2017 | 380 | Aug 13, 2016 - May 21, 2017 | Complete |
| 2017/2018 | 380 | Aug 11, 2017 - May 13, 2018 | Complete |
| 2018/2019 | 380 | Aug 10, 2018 - May 12, 2019 | Complete |
| 2019/2020 | 380 | Aug 9, 2019 - July 26, 2020 | Complete |
| **2020/2021** | **0** | **EXCLUDED** | **COVID season** |
| 2021/2022 | 380 | Aug 13, 2021 - May 22, 2022 | Complete |
| 2022/2023 | 380 | Aug 5, 2022 - May 28, 2023 | Complete |
| 2023/2024 | 380 | Aug 11, 2023 - May 19, 2024 | Complete |
| 2024/2025 | 380 | Aug 16, 2024 - May 25, 2025 | Complete |
| 2025/2026 | 130 | Aug 15, 2025 - Nov 30, 2025 | Partial (in progress) |

**Note**: Each complete season has exactly 380 matches (38 matchdays × 10 matches per matchday)

---

## Feature Categories

### 1. Match Information (6 columns)
- `Date`, `EPL_Season`, `HomeTeam`, `AwayTeam`, `FTHG`, `FTAG`, `FTR`

### 2. Team Strength Features (39 columns)

#### Elo Ratings
- `HomeElo`, `AwayElo`, `Diff_Elo`

#### Expected Goals (xG)
- `xGH`, `xGA`, `Diff_xG`

#### Squad Strength
- `Home_AvgAge`, `Away_AvgAge`, `Diff_AvgAge`
- `Home_TotalValue`, `Away_TotalValue`, `Diff_TotalValue`
- `Home_ForeignRatio`, `Away_ForeignRatio`, `Diff_ForeignRatio`

#### Discipline
- `Home_Discipline`, `Away_Discipline`, `Diff_Discipline`

#### Performance Metrics
- `Home_ShootingEff`, `Away_ShootingEff`, `Diff_ShootingEff`
- `Home_WinRate`, `Away_WinRate`, `Diff_WinRate`
- `Home_RecentForm`, `Away_RecentForm`, `Diff_RecentForm`
- `Home_Position`, `Away_Position`, `Diff_Position`

#### Time-Based Features
- `Month`, `WinterFlag`, `StartOfSeasonFlag`, `EndOfSeasonFlag`, `MatchWeek`

### 3. Additional Columns (21 columns)
- Match statistics: `HS`, `AS`, `HST`, `AST`, `HC`, `AC`, `HF`, `AF`, `HY`, `AY`, `HR`, `AR`
- Half-time data: `HTHG`, `HTAG`, `HTR`
- Other: `Referee`, `Season`, `HomePoints`, `AwayPoints`, `Home_CumPoints`, `Away_CumPoints`

---

## Target Variable

**Column**: `FTR` (Full Time Result)

| Outcome | Count | Percentage |
|---------|-------|------------|
| Home Win (H) | 1,785 | 45.4% |
| Away Win (A) | 1,223 | 31.1% |
| Draw (D) | 922 | 23.5% |

**Note**: There is a natural home advantage bias in the data (45% home wins vs 31% away wins)

---

## Minor Issues & Considerations

### 1. Missing Values

| Column | Missing | Percentage | Reason |
|--------|---------|------------|--------|
| `Away_ShootEff` | 134 | 3.4% | Teams with 0 shots on target |
| `Home_ShootEff` | 76 | 1.9% | Teams with 0 shots on target |
| `Diff_ForeignRatio` | 38 | 1.0% | Missing squad data |
| `Diff_TotalValue` | 38 | 1.0% | Missing squad data |
| `Diff_AvgAge` | 38 | 1.0% | Missing squad data |
| `xGH`, `xGA`, `Diff_xG` | 25 | 0.6% | Early 2014 matches (before xG tracking) |
| Squad features | 19 | 0.5% | Some teams/seasons not in squad database |
| Win rate features | 6-13 | 0.2-0.3% | First matches of season |

**Recommendation**: 
- Impute with median/mean for numeric features
- Or drop rows with missing values (loses ~3.4% of data)

### 2. Class Imbalance

The dataset has a natural imbalance favoring home wins:
- Home wins: 45.4%
- Away wins: 31.1%
- Draws: 23.5%

**Recommendation**: 
- Use class weights in model training
- Consider stratified sampling
- Evaluate with balanced metrics (F1-score, not just accuracy)

### 3. Time-Series Nature

This is time-series data where:
- Team performance evolves over seasons
- Recent form affects future matches
- Cannot randomly shuffle for train/test split

**Recommendation**: 
- Use time-based split (e.g., train on 2014-2023, validate on 2023/24, test on 2024/25)
- Consider walk-forward validation
- Group by `EPL_Season` for cross-validation

---

## Pre-Training Checklist

### Required Steps

1. **Handle Missing Values**
   ```python
   # Option 1: Drop rows with missing values
   df_clean = df.dropna()
   
   # Option 2: Impute with median
   from sklearn.impute import SimpleImputer
   imputer = SimpleImputer(strategy='median')
   df_imputed = imputer.fit_transform(df[numeric_columns])
   ```

2. **Feature Scaling**
   ```python
   from sklearn.preprocessing import StandardScaler
   scaler = StandardScaler()
   X_scaled = scaler.fit_transform(X)
   ```

3. **Time-Based Train/Test Split**
   ```python
   # Example: Train on 2014-2023, test on 2024/25
   train = df[df['EPL_Season'] < '2024/2025']
   test = df[df['EPL_Season'] == '2024/2025']
   ```

4. **Handle Class Imbalance**
   ```python
   from sklearn.utils.class_weight import compute_class_weight
   class_weights = compute_class_weight('balanced', 
                                         classes=np.unique(y), 
                                         y=y)
   ```

### Optional Steps

- Remove highly correlated features (though none >0.95 currently)
- Feature engineering (interaction terms, polynomial features)
- Feature selection (based on importance scores)

---

## Recommended Features for Training

### Core Features (High Predictive Power)
1. `Diff_Elo` - Elo rating difference
2. `Diff_xG` - Expected goals difference
3. `Diff_RecentForm` - Recent form difference
4. `Diff_Position` - League position difference
5. `Home_RecentForm`, `Away_RecentForm` - Team momentum
6. `Home_Position`, `Away_Position` - Current standings

### Supporting Features
7. `Diff_TotalValue` - Squad value difference
8. `Diff_WinRate` - Win rate difference
9. `Diff_ShootingEff` - Shooting efficiency difference
10. `MatchWeek` - Season progression
11. `WinterFlag` - Winter period effects

### Consider Excluding
- `Home_CumPoints`, `Away_CumPoints` - Highly correlated with Position
- `Season` - Use `EPL_Season` instead
- `Date` - Use time-based features instead

---

## Data Generation

The dataset was generated using:
- **Notebook**: `team_strength_heatmap.ipynb`
- **Script**: `fix_merged_dataset.py`
- **Verification**: `verify_merged_dataset.ipynb`

### Source Files
1. `epl-training.csv` - Match results and statistics
2. `epl-elo-fixed.csv` - Elo ratings
3. `epl_xg.csv` - Expected goals data
4. `squad_strength_compute_2025.csv` - Squad valuations and demographics
5. `discipline.csv` - Team discipline records

---

## Known Limitations

1. **2020/2021 Season Missing**: Excluded due to COVID-19 disruptions affecting match schedules and team performance
2. **Early 2014 Data**: Some xG data missing for matches before August 2014
3. **Squad Data Coverage**: Not all teams have complete squad strength data (especially promoted teams)
4. **Shooting Efficiency**: Missing when teams have 0 shots on target (rare but happens)

---

## Model Training Recommendations

### Suggested Models
1. **Gradient Boosting** (XGBoost, LightGBM, CatBoost) - Best for tabular data
2. **Random Forest** - Good baseline, handles missing values
3. **Neural Networks** - For complex patterns, requires more data preprocessing
4. **Logistic Regression** - Simple baseline for comparison

### Evaluation Metrics
- **Accuracy** - Overall correctness
- **F1-Score** (macro) - Balanced performance across classes
- **Log Loss** - Probability calibration
- **Confusion Matrix** - Per-class performance

### Cross-Validation Strategy

**Important**: Standard k-fold cross-validation is NOT appropriate for this time-series data.

#### Option 1: Simple Time-Based Split (Recommended for Final Evaluation)
```python
# Train on 2014-2023, validate on 2023/24, test on 2024/25
train = df[df['EPL_Season'] < '2023/2024']
val = df[df['EPL_Season'] == '2023/2024']
test = df[df['EPL_Season'] == '2024/2025']
```

#### Option 2: Walk-Forward Validation (Best for Model Selection)
Train on expanding window, test on next season:
```python
# Fold 1: Train on 2014-2018, test on 2018/19
# Fold 2: Train on 2014-2019, test on 2019/20
# Fold 3: Train on 2014-2021, test on 2021/22
# etc.
```
This respects temporal order and gives multiple evaluation points.

#### Option 3: Blocked Time-Series CV
Use sklearn's `TimeSeriesSplit` with season-based blocks:
```python
from sklearn.model_selection import TimeSeriesSplit
tscv = TimeSeriesSplit(n_splits=5)
# Ensures training data always comes before test data
```

**Do NOT use**: Random k-fold, stratified k-fold (they shuffle data and break temporal dependencies)

---

## Contact & Updates

For questions or issues with the training data:
- Check `verify_merged_dataset.ipynb` for data validation
- Review `team_strength_heatmap.ipynb` for feature correlations
- See `ANALYSIS_README.md` for feature engineering details

Last Updated: December 7, 2025


## Time Series Split Training:

Yes, same TimeSeriesSplit approach - The advanced models use the exact same timeseries_cv_scores(model, X, y) function that:
- Uses TimeSeriesSplit(n_splits=5) 
- Trains on earlier data, validates on later data
- Maintains temporal order

## Feature Usage:

Same features as other models - The advanced models use the identical feature set X with:

Features INCLUDED:
- HomeElo, AwayElo, EloDiff
- xGH, xGA (expected goals)
- Season, Recent form, League positions
- All 36 numeric features after preprocessing

Features EXCLUDED (same exclusions):
python
leak_cols = [
    "FTHG", "FTAG", "HTHG", "HTAG", "HTR",  # Actual match results
    "HS", "AS", "HST", "AST",               # Match statistics
    "HC", "AC", "HF", "AF",                 # Cards, fouls
    "HY", "AY", "HR", "AR",                 # Bookings
    "HomeTeam", "AwayTeam", "Referee",      # Categorical data
    "Home_ShootEff", "Away_ShootEff",       # Derived stats
    "HomePoints", "AwayPoints",             # League points
    "Home_CumPoints", "Away_CumPoints"      # Cumulative points
]
