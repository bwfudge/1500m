from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from analysis import build_analysis, validate_analysis, winner_profile


CSV_PATH = Path("output_long.csv")
GROUP_ORDER = ["Winner", "Podium", "Top 5", "Field"]
CACHE_DECORATOR = st.cache_data if hasattr(st, "cache_data") else st.cache
DEFAULT_COMPARISON_ATHLETE = "GILES Elliot"


st.set_page_config(
    page_title="1500m Winner Profile",
    page_icon="",
    layout="wide",
)


@CACHE_DECORATOR
def load_dashboard_data(csv_path: str):
    checkpoints, athletes, races, profile = build_analysis(csv_path, include_mile=False)
    validation = validate_analysis(checkpoints, athletes, races)
    return checkpoints, athletes, races, profile, validation


def apply_filters(checkpoints, athletes, races, years, competitions, selected_sources, groups, names, nats):
    cp = checkpoints.copy()
    ar = athletes.copy()
    rr = races.copy()

    if years:
        cp = cp[cp["year"].isin(years)]
        ar = ar[ar["year"].isin(years)]
        rr = rr[rr["year"].isin(years)]
    if competitions:
        cp = cp[cp["competition"].isin(competitions)]
        ar = ar[ar["competition"].isin(competitions)]
        rr = rr[rr["competition"].isin(competitions)]
    if selected_sources:
        cp = cp[cp["source_file"].isin(selected_sources)]
        ar = ar[ar["source_file"].isin(selected_sources)]
        rr = rr[rr["source_file"].isin(selected_sources)]
    if groups:
        cp = cp[cp["finish_group"].isin(groups)]
        ar = ar[ar["finish_group"].isin(groups)]
    if names:
        cp = cp[cp["name"].isin(names)]
        ar = ar[ar["name"].isin(names)]
    if nats:
        cp = cp[cp["nat"].isin(nats)]
        ar = ar[ar["nat"].isin(nats)]

    return cp, ar, rr


def line_chart(df, x, y, color, title, markers=True):
    fig = px.line(df, x=x, y=y, color=color, markers=markers, title=title)
    fig.update_layout(legend_title_text="", margin=dict(l=10, r=10, t=50, b=10))
    return fig


def position_chart(df, color, title):
    fig = px.line(df, x="distance", y="position", color=color, markers=True, title=title)
    fig.update_yaxes(autorange="reversed", title="Position in race")
    fig.update_xaxes(title="Distance")
    fig.update_layout(legend_title_text="", margin=dict(l=10, r=10, t=50, b=10))
    return fig


def download_button(df: pd.DataFrame, filename: str):
    st.download_button(
        label=f"Download {filename}",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
    )


def show_table(df: pd.DataFrame):
    st.dataframe(df)


def quality_athlete_rows(checkpoints: pd.DataFrame, athletes: pd.DataFrame) -> pd.DataFrame:
    valid_pairs = quality_pairs(checkpoints)
    if valid_pairs.empty:
        return athletes.iloc[0:0].copy()

    valid_pairs["valid_pair"] = True
    return athletes.merge(valid_pairs, on=["source_file", "name"], how="inner").drop(columns=["valid_pair"])


def quality_checkpoint_rows(checkpoints: pd.DataFrame) -> pd.DataFrame:
    valid_pairs = quality_pairs(checkpoints)
    if valid_pairs.empty:
        return checkpoints.iloc[0:0].copy()

    valid_pairs["valid_pair"] = True
    return checkpoints.merge(valid_pairs, on=["source_file", "name"], how="inner").drop(columns=["valid_pair"])


def quality_pairs(checkpoints: pd.DataFrame) -> pd.DataFrame:
    valid_pairs = (
        checkpoints.groupby(["source_file", "name"])
        .filter(lambda group: len(group) == 15 and group["split"].between(10, 20).all())
        [["source_file", "name"]]
        .drop_duplicates()
    )
    return valid_pairs


def winner_summary_text(checkpoints: pd.DataFrame, athletes: pd.DataFrame) -> str:
    quality = quality_athlete_rows(checkpoints, athletes)
    if quality.empty or quality["rank"].eq(1).sum() == 0:
        return "Not enough complete 1500m rows are available for a reliable winner-vs-field summary."

    winners = quality[quality["rank"].eq(1)]
    field = quality[~quality["rank"].eq(1)]
    if field.empty:
        return "Only winners match the current filters, so there is no field comparison available."

    top3_1200 = winners["position_1200"].le(3).mean() * 100
    lead_1300 = winners["position_1300"].eq(1).mean() * 100
    lead_1400 = winners["position_1400"].eq(1).mean() * 100
    final_300_advantage = field["final_300"].mean() - winners["final_300"].mean()

    return (
        f"Winners start around {winners['start_position'].mean():.1f}th on average, "
        f"move to {winners['position_800'].mean():.1f}th by 800m, and are usually in striking position before the bell. "
        f"In this filtered set, {top3_1200:.0f}% of winners are already top 3 by 1200m, "
        f"{lead_1300:.0f}% are leading by 1300m, and {lead_1400:.0f}% are leading by 1400m. "
        f"They gain about {winners['net_places_gained'].mean():.1f} places from the first checkpoint to the finish, "
        f"versus {field['net_places_gained'].mean():.1f} for the field. "
        f"The finishing separation is mainly over the last 300m: winners average {winners['final_300'].mean():.2f}s "
        f"against {field['final_300'].mean():.2f}s for everyone else, a {final_300_advantage:.2f}s advantage."
    )


def elliot_vs_winners_summary(checkpoints: pd.DataFrame, athletes: pd.DataFrame) -> str:
    quality = quality_athlete_rows(checkpoints, athletes)
    if quality.empty:
        return "Not enough complete 1500m rows are available for an Elliot Giles comparison."

    winners = quality[quality["rank"].eq(1)]
    elliot = quality[quality["name"].eq(DEFAULT_COMPARISON_ATHLETE)]
    field = quality[~quality["rank"].eq(1)]

    if winners.empty or elliot.empty:
        return "Elliot Giles and race winners are not both present in the current filtered clean dataset."

    return (
        f"Elliot's clean comparison set contains {len(elliot)} races. "
        f"He starts in a winner-like place: average {elliot['start_position'].mean():.1f}th at 100m versus "
        f"{winners['start_position'].mean():.1f}th for winners. The gap opens after that. "
        f"By 400m winners average {winners['position_400'].mean():.1f}th while Elliot averages "
        f"{elliot['position_400'].mean():.1f}th; by 800m it is {winners['position_800'].mean():.1f}th versus "
        f"{elliot['position_800'].mean():.1f}th; by 1200m winners are already around "
        f"position {winners['position_1200'].mean():.1f} while Elliot is around position {elliot['position_1200'].mean():.1f}. "
        f"The biggest difference is pack movement: winners gain {winners['net_places_gained'].mean():.1f} places on average, "
        f"while Elliot loses {abs(elliot['net_places_gained'].mean()):.1f}. "
        f"His final 300m is close to the field average ({elliot['final_300'].mean():.2f}s vs "
        f"{field['final_300'].mean():.2f}s), but {elliot['final_300'].mean() - winners['final_300'].mean():.2f}s slower "
        f"than winners. The practical read: he is not starting too far back; the missing piece is staying attached "
        f"and moving forward from 400m to 1200m, then matching the winner-level acceleration from 1300m home."
    )


def elliot_vs_winners_metrics(checkpoints: pd.DataFrame, athletes: pd.DataFrame) -> pd.DataFrame:
    quality = quality_athlete_rows(checkpoints, athletes)
    winners = quality[quality["rank"].eq(1)]
    elliot = quality[quality["name"].eq(DEFAULT_COMPARISON_ATHLETE)]
    field = quality[~quality["rank"].eq(1)]
    rows = []

    for label, group in [("Winner", winners), ("Elliot Giles", elliot), ("Field", field)]:
        if group.empty:
            continue
        rows.append({
            "group": label,
            "races": len(group),
            "avg_rank": group["rank"].mean(),
            "start_pos": group["start_position"].mean(),
            "pos_400": group["position_400"].mean(),
            "pos_800": group["position_800"].mean(),
            "pos_1200": group["position_1200"].mean(),
            "pos_1400": group["position_1400"].mean(),
            "net_places": group["net_places_gained"].mean(),
            "final_300": group["final_300"].mean(),
            "final_200": group["final_200"].mean(),
            "final_100": group["final_100"].mean(),
        })

    return pd.DataFrame(rows).round(2)


def elliot_race_table(checkpoints: pd.DataFrame, athletes: pd.DataFrame) -> pd.DataFrame:
    quality = quality_athlete_rows(checkpoints, athletes)
    elliot = quality[quality["name"].eq(DEFAULT_COMPARISON_ATHLETE)].copy()
    if elliot.empty:
        return elliot

    return elliot.sort_values(["year", "date"])[[
        "race_label",
        "rank",
        "official_result",
        "start_position",
        "position_400",
        "position_800",
        "position_1200",
        "position_1400",
        "net_places_gained",
        "final_300",
        "final_200",
        "final_100",
        "decisive_move_distance",
    ]]


def elliot_split_position_interpretation(checkpoints: pd.DataFrame) -> str:
    quality = quality_checkpoint_rows(checkpoints)
    if quality.empty:
        return "Not enough clean checkpoint data is available to explain Elliot's split and position relationship."

    elliot = quality[quality["name"].eq(DEFAULT_COMPARISON_ATHLETE)]
    winners = quality[quality["rank"].eq(1)]
    field = quality[~quality["rank"].eq(1)]
    if elliot.empty or winners.empty or field.empty:
        return "Elliot, winners, and field are not all present in the current clean checkpoint set."

    window = [400, 500, 600, 700, 800, 900, 1000]
    elliot_window = elliot[elliot["distance"].isin(window)]["split"].mean()
    winner_window = winners[winners["distance"].isin(window)]["split"].mean()
    field_window = field[field["distance"].isin(window)]["split"].mean()
    pos_400 = elliot[elliot["distance"].eq(400)]["position"].mean()
    pos_1000 = elliot[elliot["distance"].eq(1000)]["position"].mean()
    pos_1200 = elliot[elliot["distance"].eq(1200)]["position"].mean()
    pos_1400 = elliot[elliot["distance"].eq(1400)]["position"].mean()

    return (
        f"Your read is right: from 400m to 1000m Elliot averages {elliot_window:.2f}s per 100m, "
        f"which is quicker than winners ({winner_window:.2f}s) and the field ({field_window:.2f}s). "
        f"But position is relative to the athletes around him, not just his absolute speed. "
        f"Across his clean races he is already back around position {pos_400:.1f} at 400m, "
        f"and that faster middle section only moves him to around position {pos_1000:.1f} by 1000m. "
        f"By 1200m he is back around position {pos_1200:.1f}, while winners are usually top three. "
        f"So the issue is not raw mid-race speed; it is where that speed is spent. "
        f"He appears to be using energy from behind or in traffic to repair position, while winners use the same phase "
        f"to arrive at the front and then press again from 1300m to 1500m."
    )


def athlete_profile_line(checkpoints: pd.DataFrame, athlete_name: str, competition_choice: str) -> pd.DataFrame:
    if not athlete_name:
        return pd.DataFrame()

    athlete_rows = checkpoints[checkpoints["name"].eq(athlete_name)].copy()
    if competition_choice != "All":
        athlete_rows = athlete_rows[athlete_rows["competition"].eq(competition_choice)]

    if athlete_rows.empty:
        return pd.DataFrame()

    athlete_profile = (
        athlete_rows.groupby("distance", as_index=False)
        .agg(
            avg_split=("split", "mean"),
            median_split=("split", "median"),
            avg_position=("position", "mean"),
            avg_split_change=("split_change", "mean"),
            rows=("split", "size"),
        )
    )
    athlete_profile["winner_vs_field"] = athlete_name
    athlete_profile["competition"] = competition_choice
    return athlete_profile


def comparison_summary_table(athletes: pd.DataFrame, athlete_name: str) -> pd.DataFrame:
    rows = []
    definitions = [
        ("Winner", athletes["rank"].eq(1)),
        ("Field", ~athletes["rank"].eq(1)),
        (athlete_name, athletes["name"].eq(athlete_name)),
    ]

    for label, mask in definitions:
        group = athletes[mask]
        if group.empty:
            continue
        rows.append({
            "group": label,
            "athlete_races": len(group),
            "avg_rank": group["rank"].mean(),
            "avg_start_position": group["start_position"].mean(),
            "avg_position_800": group["position_800"].mean(),
            "avg_position_1200": group["position_1200"].mean(),
            "avg_net_places_gained": group["net_places_gained"].mean(),
            "avg_final_300": group["final_300"].mean(),
            "avg_final_200": group["final_200"].mean(),
            "avg_final_100": group["final_100"].mean(),
        })

    return pd.DataFrame(rows).round(2)


checkpoints, athletes, races, profile, validation = load_dashboard_data(str(CSV_PATH))

st.title("1500m Winner Profile Analysis")

with st.sidebar:
    st.header("Filters")
    years = st.multiselect("Year", sorted(checkpoints["year"].dropna().astype(int).unique().tolist()))
    competitions = st.multiselect("Competition", sorted(checkpoints["competition"].dropna().unique().tolist()))

    race_options = races.sort_values(["year", "competition", "race_label"])["source_file"].tolist()
    race_labels = dict(zip(races["source_file"], races["race_label"]))
    selected_sources = st.multiselect(
        "Race",
        race_options,
        format_func=lambda source: race_labels.get(source, source),
    )

    groups = st.multiselect("Finish group", GROUP_ORDER)
    nats = st.multiselect("Nationality", sorted(checkpoints["nat"].dropna().unique().tolist()))
    names = st.multiselect("Athlete", sorted(checkpoints["name"].dropna().unique().tolist()))

filtered_checkpoints, filtered_athletes, filtered_races = apply_filters(
    checkpoints,
    athletes,
    races,
    years,
    competitions,
    selected_sources,
    groups,
    names,
    nats,
)

if filtered_checkpoints.empty:
    st.warning("No rows match the current filters.")
    st.stop()

quality_filtered_checkpoints = quality_checkpoint_rows(filtered_checkpoints)
quality_filtered_athletes = quality_athlete_rows(filtered_checkpoints, filtered_athletes)
profile_checkpoints = quality_filtered_checkpoints if not quality_filtered_checkpoints.empty else filtered_checkpoints
profile_athletes = quality_filtered_athletes if not quality_filtered_athletes.empty else filtered_athletes
filtered_profile = winner_profile(profile_checkpoints)

tabs = st.tabs([
    "Overview",
    "Winner Profile",
    "Pack Movement",
    "Race Explorer",
    "Athlete Explorer",
    "Data Table",
])

with tabs[0]:
    st.subheader("Coverage")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Races", f"{filtered_races['source_file'].nunique():,}")
    c2.metric("Athlete-races", f"{len(filtered_athletes):,}")
    c3.metric("Checkpoint rows", f"{len(filtered_checkpoints):,}")
    c4.metric("Winners", f"{filtered_athletes['is_winner'].sum():,}")

    st.subheader("Elliot Giles vs Winners")
    st.info(elliot_vs_winners_summary(filtered_checkpoints, filtered_athletes))

    elliot_metrics = elliot_vs_winners_metrics(filtered_checkpoints, filtered_athletes)
    elliot_races = elliot_race_table(filtered_checkpoints, filtered_athletes)
    if not elliot_metrics.empty:
        st.markdown("**Clean comparison metrics**")
        show_table(elliot_metrics)

    if not elliot_races.empty:
        st.markdown("**Elliot Giles clean races included in this comparison**")
        show_table(elliot_races)

    st.subheader("General Winner Pattern")
    st.info(winner_summary_text(filtered_checkpoints, filtered_athletes))

    col1, col2 = st.columns(2)
    with col1:
        competition_counts = filtered_races.groupby("competition", as_index=False)["source_file"].nunique()
        competition_counts = competition_counts.rename(columns={"source_file": "races"})
        st.plotly_chart(
            px.bar(competition_counts, x="competition", y="races", title="Race Coverage by Competition"),
            use_container_width=True,
        )
    with col2:
        race_shape = filtered_races.groupby(["competition", "race_shape"], as_index=False)["source_file"].nunique()
        race_shape = race_shape.rename(columns={"source_file": "races"})
        st.plotly_chart(
            px.bar(race_shape, x="race_shape", y="races", color="competition", barmode="group", title="Race Shape"),
            use_container_width=True,
        )

    all_profile = filtered_profile[filtered_profile["competition"].eq("All")]
    overview_athlete_profile = athlete_profile_line(profile_checkpoints, DEFAULT_COMPARISON_ATHLETE, "All")
    all_profile_with_athlete = pd.concat([all_profile, overview_athlete_profile], ignore_index=True)
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(
            line_chart(all_profile_with_athlete, "distance", "avg_split", "winner_vs_field", "Average 100m Split: Winners vs Field vs Elliot Giles"),
            use_container_width=True,
        )
    with col2:
        st.plotly_chart(
            line_chart(all_profile_with_athlete, "distance", "avg_position", "winner_vs_field", "Average Position: Winners vs Field vs Elliot Giles"),
            use_container_width=True,
        )

    st.subheader("Why Faster Splits Can Still Lose Places")
    st.info(elliot_split_position_interpretation(filtered_checkpoints))

    st.subheader("Data Quality Notes")
    if validation["mile_sources_present"]:
        st.info("Bowerman Mile source is excluded from the default 1500m analysis.")
    if validation["races_without_one_winner"]:
        st.warning(f"Races without exactly one parsed winner: {validation['races_without_one_winner']}")
    if validation["incomplete_athlete_rows"]:
        st.caption(f"Incomplete parsed athlete rows: {len(validation['incomplete_athlete_rows'])}")
    excluded_rows = len(filtered_checkpoints) - len(profile_checkpoints)
    if excluded_rows > 0:
        st.caption(f"Split-profile charts exclude {excluded_rows:,} checkpoint rows with incomplete or implausible split extraction.")

with tabs[1]:
    st.subheader("Winner Profile")
    competition_choice = st.selectbox(
        "Profile competition split",
        ["All"] + sorted(filtered_checkpoints["competition"].dropna().unique().tolist()),
    )
    comparison_athletes = sorted(profile_checkpoints["name"].dropna().unique().tolist())
    default_comparison_index = comparison_athletes.index(DEFAULT_COMPARISON_ATHLETE) if DEFAULT_COMPARISON_ATHLETE in comparison_athletes else 0
    comparison_athlete = st.selectbox(
        "Comparison athlete",
        comparison_athletes,
        index=default_comparison_index,
    )
    view_profile = filtered_profile[filtered_profile["competition"].eq(competition_choice)]
    comparison_line = athlete_profile_line(profile_checkpoints, comparison_athlete, competition_choice)
    view_profile_with_athlete = pd.concat([view_profile, comparison_line], ignore_index=True)

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(
            line_chart(view_profile_with_athlete, "distance", "avg_split", "winner_vs_field", "Split Profile"),
            use_container_width=True,
        )
    with col2:
        st.plotly_chart(
            line_chart(view_profile_with_athlete, "distance", "avg_split_change", "winner_vs_field", "Acceleration Profile"),
            use_container_width=True,
        )

    comparison_summary = comparison_summary_table(profile_athletes, comparison_athlete)
    if not comparison_summary.empty:
        st.subheader("Comparison Summary")
        show_table(comparison_summary)

    closing = (
        profile_athletes.groupby("finish_group", as_index=False)[["final_300", "final_200", "final_100"]]
        .mean()
        .melt(id_vars="finish_group", var_name="closing_window", value_name="seconds")
    )
    closing["finish_group"] = pd.Categorical(closing["finish_group"], GROUP_ORDER, ordered=True)
    closing = closing.sort_values(["finish_group", "closing_window"])
    st.plotly_chart(
        px.bar(closing, x="closing_window", y="seconds", color="finish_group", barmode="group", title="Closing Speed by Finish Group"),
        use_container_width=True,
    )

    winner_moves = profile_athletes[profile_athletes["is_winner"]]
    show_table(
        winner_moves.sort_values(["year", "race_label"])[[
            "race_label",
            "name",
            "competition",
            "start_position",
            "position_800",
            "position_1200",
            "net_places_gained",
            "decisive_move_distance",
            "final_300",
            "final_100",
        ]],
    )

with tabs[2]:
    st.subheader("Pack Movement")
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(
            px.scatter(
                filtered_athletes,
                x="start_position",
                y="net_places_gained",
                color="finish_group",
                hover_data=["name", "race_label", "rank", "final_300", "decisive_move_distance"],
                title="Start Position vs Places Gained",
            ),
            use_container_width=True,
        )
    with col2:
        winner_positions = filtered_checkpoints[filtered_checkpoints["is_winner"]]
        st.plotly_chart(
            px.histogram(
                winner_positions,
                x="position",
                color="distance_label",
                barmode="overlay",
                title="Where Winners Sit at Each Checkpoint",
            ),
            use_container_width=True,
        )

    position_heat = (
        filtered_checkpoints.groupby(["finish_group", "distance"], as_index=False)["position"]
        .mean()
        .pivot(index="finish_group", columns="distance", values="position")
        .reindex(GROUP_ORDER)
    )
    fig = px.imshow(
        position_heat,
        aspect="auto",
        color_continuous_scale="Viridis_r",
        labels=dict(x="Distance", y="Finish group", color="Avg position"),
        title="Average Pack Position Heatmap",
    )
    st.plotly_chart(fig, use_container_width=True)

with tabs[3]:
    st.subheader("Race Explorer")
    race_source = st.selectbox(
        "Select race",
        filtered_races.sort_values(["year", "race_label"])["source_file"].tolist(),
        format_func=lambda source: race_labels.get(source, source),
    )
    race_cp = filtered_checkpoints[filtered_checkpoints["source_file"].eq(race_source)].copy()
    race_ar = filtered_athletes[filtered_athletes["source_file"].eq(race_source)].copy()

    race_cp["highlight"] = race_cp["rank"].apply(lambda r: "Winner" if r == 1 else "Field")
    st.plotly_chart(position_chart(race_cp, "name", "Position Trajectory"), use_container_width=True)
    st.plotly_chart(
        px.line(
            race_cp,
            x="distance",
            y="split",
            color="name",
            markers=True,
            title="Split Trajectory",
        ),
        use_container_width=True,
    )
    show_table(
        race_ar.sort_values("rank")[[
            "rank",
            "name",
            "nat",
            "official_result",
            "start_position",
            "position_800",
            "position_1200",
            "net_places_gained",
            "final_300",
            "final_100",
            "decisive_move_distance",
        ]],
    )

with tabs[4]:
    st.subheader("Athlete Explorer")
    athlete_options = sorted(filtered_checkpoints["name"].dropna().unique().tolist())
    default_athlete_index = athlete_options.index(DEFAULT_COMPARISON_ATHLETE) if DEFAULT_COMPARISON_ATHLETE in athlete_options else 0
    athlete_name = st.selectbox("Select athlete", athlete_options, index=default_athlete_index)
    explorer_checkpoints = profile_checkpoints
    explorer_athletes = profile_athletes
    athlete_cp = explorer_checkpoints[explorer_checkpoints["name"].eq(athlete_name)]
    athlete_ar = explorer_athletes[explorer_athletes["name"].eq(athlete_name)]

    baseline = (
        explorer_checkpoints.groupby(["winner_vs_field", "distance"], as_index=False)
        .agg(avg_split=("split", "mean"), avg_position=("position", "mean"))
    )
    athlete_avg = (
        athlete_cp.groupby("distance", as_index=False)
        .agg(avg_split=("split", "mean"), avg_position=("position", "mean"))
    )
    athlete_avg["winner_vs_field"] = athlete_name

    if len(athlete_ar) < len(filtered_athletes[filtered_athletes["name"].eq(athlete_name)]):
        st.caption(
            "This view excludes incomplete or implausible extracted races for the selected athlete, "
            "which removes split artifacts from the profile line."
        )

    split_compare = pd.concat([
        baseline.rename(columns={"avg_split": "value"})[["winner_vs_field", "distance", "value"]],
        athlete_avg.rename(columns={"avg_split": "value"})[["winner_vs_field", "distance", "value"]],
    ])
    position_compare = pd.concat([
        baseline.rename(columns={"avg_position": "value"})[["winner_vs_field", "distance", "value"]],
        athlete_avg.rename(columns={"avg_position": "value"})[["winner_vs_field", "distance", "value"]],
    ])

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(line_chart(split_compare, "distance", "value", "winner_vs_field", "Athlete Split vs Baseline"), use_container_width=True)
    with col2:
        fig = px.line(position_compare, x="distance", y="value", color="winner_vs_field", markers=True, title="Athlete Position vs Baseline")
        fig.update_yaxes(autorange="reversed", title="Position")
        st.plotly_chart(fig, use_container_width=True)

    show_table(
        athlete_ar.sort_values(["year", "date"])[[
            "date",
            "race_label",
            "competition",
            "rank",
            "official_result",
            "start_position",
            "net_places_gained",
            "final_300",
            "final_100",
            "split_std",
        ]],
    )

with tabs[5]:
    st.subheader("Data Table")
    table_choice = st.radio("Table", ["Checkpoint rows", "Athlete-race summary", "Race summary"], horizontal=True)
    if table_choice == "Checkpoint rows":
        table = filtered_checkpoints
        filename = "checkpoint_rows_enriched.csv"
    elif table_choice == "Athlete-race summary":
        table = filtered_athletes
        filename = "athlete_race_summary.csv"
    else:
        table = filtered_races
        filename = "race_summary.csv"

    show_table(table)
    download_button(table, filename)
