from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple, Union

import numpy as np
import pandas as pd


DISTANCES = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500]
DEFAULT_CSV = Path("output_long.csv")
MILE_MARKER = "1_Mile"


def time_to_seconds(value: str) -> float:
    value = str(value).strip()
    if ":" in value:
        minutes, seconds = value.split(":", 1)
        return int(minutes) * 60 + float(seconds)
    return float(value)


def load_long_data(csv_path: Union[Path, str] = DEFAULT_CSV, include_mile: bool = False) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = fix_known_metadata(df)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["year"] = df["date"].dt.year
    df["source_stem"] = df["source_file"].str.replace(".pdf", "", regex=False)
    df["is_mile"] = df["source_file"].str.contains(MILE_MARKER, case=False, na=False)

    if not include_mile:
        df = df[~df["is_mile"]].copy()

    df["race_label"] = df.apply(make_race_label, axis=1)
    return df


def fix_known_metadata(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    olympics = out["source_file"].str.contains("Olympics", case=False, na=False)
    out.loc[olympics, "date"] = "2024-08-06"
    out.loc[olympics, "location"] = "Stade de France - Paris (FRA)"
    return out


def make_race_label(row: pd.Series) -> str:
    year = "" if pd.isna(row.get("year")) else str(int(row["year"]))
    location = str(row.get("location") or "").split(" - ")[-1].strip()
    if not location:
        location = row["source_stem"].replace("_Race_Analysis", "")
    competition = row.get("competition", "")
    return f"{year} | {competition} | {location}"


def finish_group(rank: int) -> str:
    if rank == 1:
        return "Winner"
    if rank <= 3:
        return "Podium"
    if rank <= 5:
        return "Top 5"
    return "Field"


def official_result_seconds(value: str) -> float:
    try:
        return time_to_seconds(value)
    except (TypeError, ValueError):
        return np.nan


def enriched_checkpoints(df: pd.DataFrame) -> pd.DataFrame:
    out = ensure_finish_checkpoints(df)
    out["is_winner"] = out["rank"].eq(1)
    out["is_podium"] = out["rank"].le(3)
    out["finish_group"] = out["rank"].apply(finish_group)
    out["winner_vs_field"] = np.where(out["is_winner"], "Winner", "Field")
    out = out.sort_values(["source_file", "name", "distance"])
    out["position_change"] = out.groupby(["source_file", "name"])["position"].diff()
    out["places_gained_segment"] = -out["position_change"]
    out["split_change"] = out.groupby(["source_file", "name"])["split"].diff()
    out["split_rank_in_race"] = out.groupby(["source_file", "distance"])["split"].rank(method="min")
    out["split_percentile_in_race"] = out.groupby(["source_file", "distance"])["split"].rank(pct=True)
    out["distance_label"] = out["distance"].astype(str) + "m"
    return out


def ensure_finish_checkpoints(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["derived_finish"] = False
    additions = []

    for _, group in out.groupby(["source_file", "name"], dropna=False):
        if 1500 in set(group["distance"]):
            continue
        if group.empty or group["distance"].max() < 1400:
            continue

        last = group.sort_values("distance").iloc[-1].copy()
        try:
            result_sec = time_to_seconds(last["official_result"])
        except (TypeError, ValueError):
            continue

        split = round(result_sec - float(last["cum_sec"]), 2)
        if split <= 0 or split > 30:
            continue

        last["distance"] = 1500
        last["cum_time"] = last["official_result"]
        last["cum_sec"] = result_sec
        last["position"] = int(last["rank"])
        last["split"] = split
        last["derived_finish"] = True
        additions.append(last)

    if additions:
        out = pd.concat([out, pd.DataFrame(additions)], ignore_index=True)

    return out


def _value_at(group: pd.DataFrame, column: str, distance: int) -> Optional[float]:
    values = group.loc[group["distance"].eq(distance), column]
    if values.empty:
        return np.nan
    return values.iloc[0]


def _sum_splits(group: pd.DataFrame, distances: Iterable[int]) -> float:
    values = group.loc[group["distance"].isin(distances), "split"]
    if values.empty:
        return np.nan
    return float(values.sum())


def athlete_race_summary(checkpoints: pd.DataFrame) -> pd.DataFrame:
    rows = []
    keys = ["source_file", "race_label", "competition", "year", "date", "location", "name", "nat", "rank", "official_result"]

    for values, group in checkpoints.groupby(keys, dropna=False):
        record = dict(zip(keys, values))
        group = group.sort_values("distance")

        positions = group["position"]
        splits = group["split"]
        split_changes = group["split_change"].dropna()
        move_changes = group["position_change"].dropna()

        record.update({
            "finish_group": finish_group(int(record["rank"])),
            "is_winner": int(record["rank"]) == 1,
            "checkpoints": int(group["distance"].nunique()),
            "start_position": _value_at(group, "position", 100),
            "position_400": _value_at(group, "position", 400),
            "position_800": _value_at(group, "position", 800),
            "position_1100": _value_at(group, "position", 1100),
            "position_1200": _value_at(group, "position", 1200),
            "position_1300": _value_at(group, "position", 1300),
            "position_1400": _value_at(group, "position", 1400),
            "finish_position": int(record["rank"]),
            "best_position": float(positions.min()),
            "worst_position": float(positions.max()),
            "net_places_gained": _value_at(group, "position", 100) - int(record["rank"]),
            "first_400": _sum_splits(group, [100, 200, 300, 400]),
            "middle_700": _sum_splits(group, [500, 600, 700, 800, 900, 1000, 1100]),
            "final_400": _sum_splits(group, [1200, 1300, 1400, 1500]),
            "final_300": _sum_splits(group, [1300, 1400, 1500]),
            "final_200": _sum_splits(group, [1400, 1500]),
            "final_100": _sum_splits(group, [1500]),
            "fastest_100": float(splits.min()),
            "fastest_100_distance": int(group.loc[splits.idxmin(), "distance"]),
            "slowest_100": float(splits.max()),
            "slowest_100_distance": int(group.loc[splits.idxmax(), "distance"]),
            "split_std": float(splits.std(ddof=0)),
            "mean_split": float(splits.mean()),
            "biggest_acceleration": float(split_changes.min()) if not split_changes.empty else np.nan,
            "biggest_deceleration": float(split_changes.max()) if not split_changes.empty else np.nan,
            "largest_move": float((-move_changes).max()) if not move_changes.empty else np.nan,
            "largest_drop": float(move_changes.max()) if not move_changes.empty else np.nan,
        })

        if not move_changes.empty:
            best_move_index = (-move_changes).idxmax()
            worst_drop_index = move_changes.idxmax()
            record["decisive_move_distance"] = int(group.loc[best_move_index, "distance"])
            record["largest_drop_distance"] = int(group.loc[worst_drop_index, "distance"])
        else:
            record["decisive_move_distance"] = np.nan
            record["largest_drop_distance"] = np.nan

        record["late_speedup"] = record["middle_700"] / 7 - record["final_300"] / 3
        rows.append(record)

    summary = pd.DataFrame(rows)
    if summary.empty:
        return summary

    summary["front_running_score"] = 1 / summary[["position_400", "position_800", "position_1100", "position_1200"]].mean(axis=1)
    summary["comeback_score"] = summary["worst_position"] - summary["finish_position"]
    return summary


def race_summary(athletes: pd.DataFrame) -> pd.DataFrame:
    if athletes.empty:
        return athletes.copy()

    race_rows = []
    for source_file, group in athletes.groupby("source_file"):
        winner = group[group["rank"].eq(1)].head(1)
        winner_row = winner.iloc[0] if not winner.empty else None
        row = {
            "source_file": source_file,
            "race_label": group["race_label"].iloc[0],
            "competition": group["competition"].iloc[0],
            "year": group["year"].iloc[0],
            "date": group["date"].iloc[0],
            "location": group["location"].iloc[0],
            "athletes_parsed": int(group["name"].nunique()),
            "winner": winner_row["name"] if winner_row is not None else None,
            "winning_time": winner_row["official_result"] if winner_row is not None else None,
            "winning_time_sec": official_result_seconds(winner_row["official_result"]) if winner_row is not None else np.nan,
            "winner_start_position": winner_row["start_position"] if winner_row is not None else np.nan,
            "winner_position_800": winner_row["position_800"] if winner_row is not None else np.nan,
            "winner_position_1200": winner_row["position_1200"] if winner_row is not None else np.nan,
            "winner_final_300": winner_row["final_300"] if winner_row is not None else np.nan,
            "field_final_300_avg": group.loc[~group["rank"].eq(1), "final_300"].mean(),
            "winner_net_places_gained": winner_row["net_places_gained"] if winner_row is not None else np.nan,
            "winner_decisive_move_distance": winner_row["decisive_move_distance"] if winner_row is not None else np.nan,
        }
        race_rows.append(row)

    races = pd.DataFrame(race_rows)
    q_fast = races["winning_time_sec"].quantile(0.33)
    q_slow = races["winning_time_sec"].quantile(0.67)
    races["race_shape"] = np.select(
        [races["winning_time_sec"].le(q_fast), races["winning_time_sec"].ge(q_slow)],
        ["Fast", "Slow"],
        default="Medium",
    )
    return races


def winner_profile(checkpoints: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        checkpoints.groupby(["competition", "winner_vs_field", "distance"], dropna=False)
        .agg(
            avg_split=("split", "mean"),
            median_split=("split", "median"),
            avg_position=("position", "mean"),
            avg_split_change=("split_change", "mean"),
            rows=("split", "size"),
        )
        .reset_index()
    )
    overall = (
        checkpoints.groupby(["winner_vs_field", "distance"], dropna=False)
        .agg(
            avg_split=("split", "mean"),
            median_split=("split", "median"),
            avg_position=("position", "mean"),
            avg_split_change=("split_change", "mean"),
            rows=("split", "size"),
        )
        .reset_index()
    )
    overall["competition"] = "All"
    return pd.concat([overall, grouped], ignore_index=True)


def build_analysis(csv_path: Union[Path, str] = DEFAULT_CSV, include_mile: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    long_df = load_long_data(csv_path, include_mile=include_mile)
    checkpoints = enriched_checkpoints(long_df)
    athletes = athlete_race_summary(checkpoints)
    races = race_summary(athletes)
    profile = winner_profile(checkpoints)
    return checkpoints, athletes, races, profile


def validate_analysis(checkpoints: pd.DataFrame, athletes: pd.DataFrame, races: pd.DataFrame) -> Dict[str, object]:
    winners_per_race = athletes.groupby("source_file")["rank"].apply(lambda s: int(s.eq(1).sum()))
    winner_checkpoint_counts = checkpoints[checkpoints["rank"].eq(1)].groupby("source_file")["distance"].nunique()
    incomplete = athletes[athletes["checkpoints"].lt(len(DISTANCES))]

    return {
        "race_count": int(races["source_file"].nunique()),
        "athlete_race_count": int(len(athletes)),
        "checkpoint_rows": int(len(checkpoints)),
        "competitions": sorted(checkpoints["competition"].dropna().unique().tolist()),
        "races_without_one_winner": winners_per_race[winners_per_race.ne(1)].to_dict(),
        "winner_checkpoint_gaps": winner_checkpoint_counts[winner_checkpoint_counts.lt(len(DISTANCES))].to_dict(),
        "incomplete_athlete_rows": incomplete[["source_file", "name", "rank", "checkpoints"]].to_dict("records"),
        "mile_sources_present": sorted(checkpoints.loc[checkpoints["is_mile"], "source_file"].unique().tolist()),
    }
