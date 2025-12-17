import pandas as pd
import numpy as np

def get_epl_season(date):
    """Convert date to EPL season (e.g., 2014/2015)"""
    if date.month >= 8:
        return f"{date.year}/{date.year+1}"
    else:
        return f"{date.year-1}/{date.year}"

print("Loading data...")
epl_training = pd.read_csv('data/teamStrength/epl-training.csv')
epl_elo_data = pd.read_csv('data/teamStrength/epl-elo-fixed.csv')
squad_strength = pd.read_csv('data/teamStrength/squad_strength_compute_2025.csv')
discipline = pd.read_csv('data/teamStrength/discipline.csv')
epl_xg = pd.read_csv('data/matchUpStrength/epl_xg.csv')

epl_training = epl_training.iloc[:, :22]
epl_training['Date'] = pd.to_datetime(epl_training['Date'], format='%d/%m/%Y')
epl_training = epl_training.drop_duplicates(subset=['Date', 'HomeTeam', 'AwayTeam'], keep='first')

epl_elo_data['Date'] = pd.to_datetime(epl_elo_data['Date'], format='%d/%m/%Y')
epl_xg['date'] = pd.to_datetime(epl_xg['date'], format='%d/%m/%Y')

print("Merging Elo data...")
epl_elo = epl_training.merge(epl_elo_data, on=['Date', 'HomeTeam', 'AwayTeam'], how='left')
epl_elo['EPL_Season'] = epl_elo['Date'].apply(get_epl_season)

print("Filtering by EPL seasons...")
# Filter: 2014/15 through 2025/26 (up to Nov 30, 2025), exclude 2020/21
epl_elo = epl_elo[epl_elo['Date'] <= '2025-11-30']
epl_elo = epl_elo[epl_elo['EPL_Season'] >= '2014/2015']
epl_elo = epl_elo[epl_elo['EPL_Season'] != '2020/2021']
epl_elo = epl_elo.drop_duplicates(subset=['Date', 'HomeTeam', 'AwayTeam'], keep='first')

print(f"After filtering: {len(epl_elo)} matches")
print(f"Seasons: {sorted(epl_elo['EPL_Season'].unique())}")

print("\nMerging xG data...")
epl_xg = epl_xg[epl_xg['date'] <= '2025-11-30']
epl_xg['EPL_Season'] = epl_xg['date'].apply(get_epl_season)
epl_xg = epl_xg[epl_xg['EPL_Season'] >= '2014/2015']
epl_xg = epl_xg[epl_xg['EPL_Season'] != '2020/2021']

epl_xg = epl_xg.sort_values('date').reset_index(drop=True)
epl_xg['match_num'] = epl_xg.groupby('date').cumcount()

epl_elo = epl_elo.sort_values('Date').reset_index(drop=True)
epl_elo['match_num'] = epl_elo.groupby('Date').cumcount()

epl_elo = epl_elo.merge(epl_xg[['date', 'match_num', 'xGH', 'xGA']], left_on=['Date', 'match_num'], right_on=['date', 'match_num'], how='left').drop(columns=['date', 'match_num'])

print(f"After xG merge: {len(epl_elo)} matches")

# Map squad team names
team_map = {'Arsenal FC': 'Arsenal', 'Aston Villa': 'Aston Villa', 'Burnley FC': 'Burnley', 'Chelsea FC': 'Chelsea', 'Crystal Palace': 'Crystal Palace', 'Everton FC': 'Everton', 'Hull City': 'Hull', 'Leicester City': 'Leicester', 'Liverpool FC': 'Liverpool', 'Manchester City': 'Man City', 'Manchester United': 'Man United', 'Newcastle United': 'Newcastle', 'Queens Park Rangers': 'QPR', 'Southampton FC': 'Southampton', 'Stoke City': 'Stoke', 'Sunderland AFC': 'Sunderland', 'Swansea City': 'Swansea', 'Tottenham Hotspur': 'Tottenham', 'West Bromwich Albion': 'West Brom', 'West Ham United': 'West Ham', 'Fulham FC': 'Fulham', 'Norwich City': 'Norwich', 'Cardiff City': 'Cardiff', 'Watford FC': 'Watford', 'AFC Bournemouth': 'Bournemouth', 'Brighton & Hove Albion': 'Brighton', 'Huddersfield Town': 'Huddersfield', 'Wolverhampton Wanderers': 'Wolves', 'Sheffield United': 'Sheffield United', 'Leeds United': 'Leeds', 'Brentford FC': 'Brentford', 'Nottingham Forest': "Nott'm Forest", 'Luton Town': 'Luton', 'Ipswich Town': 'Ipswich'}
squad_strength['Team'] = squad_strength['squad'].map(team_map).fillna(squad_strength['squad'])
squad_strength = squad_strength.rename(columns={'season': 'Season'})
squad_strength['Season'] = squad_strength['Season'].astype(int)
discipline['Season'] = discipline['Season'].astype(int)

# Map EPL season to calendar year for merging (use start year)
epl_elo['Season'] = epl_elo['EPL_Season'].str[:4].astype(int)

print("\nComputing features...")
epl_elo['Home_ShootEff'] = epl_elo['FTHG'] / epl_elo['HST'].replace(0, np.nan)
epl_elo['Away_ShootEff'] = epl_elo['FTAG'] / epl_elo['AST'].replace(0, np.nan)

home_shoot = epl_elo.groupby(['EPL_Season', 'HomeTeam'])['Home_ShootEff'].mean().reset_index()
home_shoot.columns = ['EPL_Season', 'Team', 'ShootingEfficiency']
away_shoot = epl_elo.groupby(['EPL_Season', 'AwayTeam'])['Away_ShootEff'].mean().reset_index()
away_shoot.columns = ['EPL_Season', 'Team', 'ShootingEfficiency']
shooting_eff = pd.concat([home_shoot, away_shoot]).groupby(['EPL_Season', 'Team'])['ShootingEfficiency'].mean().reset_index()

home_wins = epl_elo[epl_elo['FTR'] == 'H'].groupby(['EPL_Season', 'HomeTeam']).size()
home_matches = epl_elo.groupby(['EPL_Season', 'HomeTeam']).size()
home_wr = (home_wins / home_matches).reset_index(name='WinRate')
home_wr.columns = ['EPL_Season', 'Team', 'WinRate']
away_wins = epl_elo[epl_elo['FTR'] == 'A'].groupby(['EPL_Season', 'AwayTeam']).size()
away_matches = epl_elo.groupby(['EPL_Season', 'AwayTeam']).size()
away_wr = (away_wins / away_matches).reset_index(name='WinRate')
away_wr.columns = ['EPL_Season', 'Team', 'WinRate']
win_rate = pd.concat([home_wr, away_wr]).groupby(['EPL_Season', 'Team'])['WinRate'].mean().reset_index()

epl_elo['HomePoints'] = epl_elo['FTR'].map({'H': 3, 'D': 1, 'A': 0})
epl_elo['AwayPoints'] = epl_elo['FTR'].map({'A': 3, 'D': 1, 'H': 0})

def calc_recent_form(df, team_col, points_col):
    df = df.sort_values('Date')
    return df.groupby([team_col, 'EPL_Season'])[points_col].rolling(5, min_periods=1).mean().reset_index(level=[0,1], drop=True)

epl_elo['Home_RecentForm'] = calc_recent_form(epl_elo, 'HomeTeam', 'HomePoints')
epl_elo['Away_RecentForm'] = calc_recent_form(epl_elo, 'AwayTeam', 'AwayPoints')

epl_elo = epl_elo.sort_values(['EPL_Season', 'Date'])
epl_elo['Home_CumPoints'] = epl_elo.groupby(['EPL_Season', 'HomeTeam'])['HomePoints'].cumsum()
epl_elo['Away_CumPoints'] = epl_elo.groupby(['EPL_Season', 'AwayTeam'])['AwayPoints'].cumsum()
epl_elo['Home_Position'] = epl_elo.groupby(['EPL_Season', 'Date'])['Home_CumPoints'].rank(ascending=False, method='min')
epl_elo['Away_Position'] = epl_elo.groupby(['EPL_Season', 'Date'])['Away_CumPoints'].rank(ascending=False, method='min')

print("Merging squad and discipline data...")
df = epl_elo.merge(squad_strength[['Season', 'Team', 'average_age', 'total_value_eur_mil', 'foreign_ratio']], left_on=['Season', 'HomeTeam'], right_on=['Season', 'Team'], how='left').drop(columns=['Team'])
df = df.rename(columns={'average_age': 'Home_AvgAge', 'total_value_eur_mil': 'Home_TotalValue', 'foreign_ratio': 'Home_ForeignRatio'})
df = df.merge(squad_strength[['Season', 'Team', 'average_age', 'total_value_eur_mil', 'foreign_ratio']], left_on=['Season', 'AwayTeam'], right_on=['Season', 'Team'], how='left').drop(columns=['Team'])
df = df.rename(columns={'average_age': 'Away_AvgAge', 'total_value_eur_mil': 'Away_TotalValue', 'foreign_ratio': 'Away_ForeignRatio'})
df = df.merge(discipline[['Season', 'Team', 'discipline_index']], left_on=['Season', 'HomeTeam'], right_on=['Season', 'Team'], how='left').drop(columns=['Team'])
df = df.rename(columns={'discipline_index': 'Home_Discipline'})
df = df.merge(discipline[['Season', 'Team', 'discipline_index']], left_on=['Season', 'AwayTeam'], right_on=['Season', 'Team'], how='left').drop(columns=['Team'])
df = df.rename(columns={'discipline_index': 'Away_Discipline'})
df = df.merge(shooting_eff.rename(columns={'ShootingEfficiency': 'Home_ShootingEff'}), left_on=['EPL_Season', 'HomeTeam'], right_on=['EPL_Season', 'Team'], how='left').drop(columns=['Team'])
df = df.merge(shooting_eff.rename(columns={'ShootingEfficiency': 'Away_ShootingEff'}), left_on=['EPL_Season', 'AwayTeam'], right_on=['EPL_Season', 'Team'], how='left').drop(columns=['Team'])
df = df.merge(win_rate.rename(columns={'WinRate': 'Home_WinRate'}), left_on=['EPL_Season', 'HomeTeam'], right_on=['EPL_Season', 'Team'], how='left').drop(columns=['Team'])
df = df.merge(win_rate.rename(columns={'WinRate': 'Away_WinRate'}), left_on=['EPL_Season', 'AwayTeam'], right_on=['EPL_Season', 'Team'], how='left').drop(columns=['Team'])

print("Computing difference features...")
df['Diff_Elo'] = df['HomeElo'] - df['AwayElo']
df['Diff_AvgAge'] = df['Home_AvgAge'] - df['Away_AvgAge']
df['Diff_TotalValue'] = df['Home_TotalValue'] - df['Away_TotalValue']
df['Diff_ForeignRatio'] = df['Home_ForeignRatio'] - df['Away_ForeignRatio']
df['Diff_Discipline'] = df['Home_Discipline'] - df['Away_Discipline']
df['Diff_ShootingEff'] = df['Home_ShootingEff'] - df['Away_ShootingEff']
df['Diff_WinRate'] = df['Home_WinRate'] - df['Away_WinRate']
df['Diff_RecentForm'] = df['Home_RecentForm'] - df['Away_RecentForm']
df['Diff_Position'] = df['Away_Position'] - df['Home_Position']
df['Diff_xG'] = df['xGH'] - df['xGA']

df['Month'] = df['Date'].dt.month
df['WinterFlag'] = df['Month'].isin([12, 1, 2]).astype(int)
df['StartOfSeasonFlag'] = df['Month'].isin([8, 9]).astype(int)
df['EndOfSeasonFlag'] = df['Month'].isin([4, 5]).astype(int)
df['MatchWeek'] = df.groupby('EPL_Season').cumcount() + 1

print(f"\nFinal: {len(df)} matches, {df.shape[1]} columns")
print(f"\nMatches per EPL season:")
print(df.groupby('EPL_Season').size())

print("\nSaving...")
df.to_csv('data/teamStrength/merged_complete_dataset.csv', index=False)
print("Done!")
