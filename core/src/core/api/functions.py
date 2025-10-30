import json
import requests
from typing import Literal
from datetime import datetime

from .main import GraphQLClient
from core.structures.models import RaceModel
from core.utils import safe_parse_date, get_priority_list_df


def get_races(
    race_type: str,
    start_date: int | None = None,
    end_date: int | None = None,
    raceids: list[int] | None = None,
    tracks: list[int] | None = None,
    use_graphql_data: bool = True,
) -> list[RaceModel]:
    start_date = safe_parse_date(start_date, datetime.strptime("20000101", "%Y%m%d"))
    end_date = safe_parse_date(end_date, datetime.today())

    if raceids and isinstance(raceids, list):
        date_list = [int(str(date)[:8]) for date in raceids]
        start_date = min(date_list)
        end_date = max(date_list)
        print(
            f"specify raceids, the data will be filtered within {start_date} - {end_date}"
        )

    priority_df = get_priority_list_df(
        race_type=race_type, start_date=start_date, end_date=end_date
    )
    if not priority_df.empty:
        if raceids:
            priority_df = priority_df[priority_df["raceid"].isin(raceids)]
        if tracks:
            priority_df = priority_df[priority_df["trackid"].isin(tracks)]
        priority_df["type"] = race_type
        priority_df["program"] = priority_df["amtote_code"]
        priority_df = priority_df[
            [
                "raceid",
                "track",
                "nh",
                "type",
                "program",
                "width",
                "height",
                "course",
                "distance",
            ]
        ]
    try:
        priority_races = [
            RaceModel(**data) for data in priority_df.to_dict(orient="records")
        ]
    except TypeError as e:
        raise RuntimeError(f"Failed to convert priorities to RaceModel: {e}")

    if not use_graphql_data:
        return priority_races

    graphql_client = GraphQLClient()

    if priority_df.empty:
        print("No data found in priority list, all data will be fetched from API")
        return graphql_client.get_races(
            type=race_type,
            raceids=raceids,
            tracks=tracks,
            start_date=start_date,
            end_date=end_date,
        )

    if raceids is not None:
        priority_raceids = priority_df["raceid"].to_list()
        missing_in_raceids = list(set(raceids) - set(priority_raceids))
        if missing_in_raceids:
            races = graphql_client.get_races_by_ids(missing_in_raceids)
            return [*priority_races, *races]

    races = []
    last_race = max(priority_races, key=lambda r: r.raceid)
    last_race_date = int(str(last_race.raceid)[:8]) if last_race.raceid else None

    if last_race_date is not None:
        if last_race_date < end_date:
            if tracks:
                races = graphql_client.get_races_by_tracks(
                    type=race_type,
                    tracks=tracks,
                    start_date=last_race_date,
                    end_date=end_date,
                )
            else:
                races = graphql_client.get_races_by_dates(
                    type=race_type, start_date=last_race_date, end_date=end_date
                )
    return [*priority_races, *races]


def send_slack_alert(
    message: str,
    channel: str = None,
    alert_type: Literal["normal", "strong"] = "normal",
):
    """
    Send a Slack alert with customizable alert type.

    Args:
        message (str): The message text to send.
        channel (str, optional): Slack channel override.
        alert_type (str, optional): "normal", "strong".
    """
    slack_webhook_url = os.getenv("SLACK_WEBHOOK_URL")

    if not slack_webhook_url:
        print("⚠️ Slack webhook URL not configured in .env. Cannot send alert.")
        return

    # Format message based on alert type
    print(alert_type)
    if alert_type == "strong":
        # Loud notification with @here
        message = f"🚨 *ALERT!* 🚨 <!here> \n{message}"

    payload = {"text": message}
    if channel:
        payload["channel"] = channel

    try:
        response = requests.post(
            slack_webhook_url,
            data=json.dumps(payload),
            headers={"Content-Type": "application/json"},
        )
        response.raise_for_status()
        print(f"✅ Slack alert ({alert_type})")
    except requests.exceptions.RequestException as e:
        print(f"❌ Error sending Slack alert: {e}")
